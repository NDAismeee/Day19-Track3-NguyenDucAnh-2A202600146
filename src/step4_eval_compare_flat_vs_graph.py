from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

from graphrag_eval.openai_answer import answer_with_context, judge_answers
from graphrag_eval.tfidf_index import build_tf_idf_index, cosine_top_k, format_context_snippets, load_chunks_for_files
from graphrag_step1.openai_client import get_openai_client
from graphrag_step3.graph_query import answer_with_graphrag, load_graph_pickled


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark-json", type=Path, default=Path("data/graphrag_benchmark_20_questions.json"))
    parser.add_argument("--docs-dir", type=Path, default=Path("data/docs"))
    parser.add_argument("--graph", type=Path, default=Path("artifacts/graph_nx.gpickle"))
    parser.add_argument("--env-path", type=Path, default=Path(".env"))
    parser.add_argument("--model", type=str, default="gpt-4o-mini")
    parser.add_argument("--top-k", type=int, default=4)
    parser.add_argument("--target-chars", type=int, default=1400)
    parser.add_argument("--overlap-chars", type=int, default=200)
    parser.add_argument("--only-hard", action="store_true")
    parser.add_argument("--hard-difficulties", type=str, default="medium,hard")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--out-csv", type=Path, default=Path("artifacts/step4_eval_results.csv"))
    parser.add_argument("--out-jsonl", type=Path, default=Path("artifacts/step4_eval_results.jsonl"))
    args = parser.parse_args()

    reconf = getattr(sys.stdout, "reconfigure", None)
    if callable(reconf):
        reconf(encoding="utf-8", errors="replace")

    repo_root = Path(__file__).resolve().parents[1]
    bench_path = (repo_root / args.benchmark_json).resolve()
    docs_dir = (repo_root / args.docs_dir).resolve()
    graph_path = (repo_root / args.graph).resolve()
    env_path = (repo_root / args.env_path).resolve()
    out_csv = (repo_root / args.out_csv).resolve()
    out_jsonl = (repo_root / args.out_jsonl).resolve()

    if not bench_path.exists():
        raise SystemExit(f"Benchmark not found: {bench_path}")
    if not graph_path.exists():
        raise SystemExit(f"Graph not found: {graph_path}")
    if not docs_dir.exists():
        raise SystemExit(f"Docs dir not found: {docs_dir}")

    bench = json.loads(bench_path.read_text(encoding="utf-8"))
    questions = bench.get("benchmark_questions", []) or []

    allowed = {d.strip().casefold() for d in args.hard_difficulties.split(",") if d.strip()}
    if args.only_hard:
        questions = [q for q in questions if str(q.get("difficulty", "")).casefold() in allowed]

    if args.limit and args.limit > 0:
        questions = questions[: args.limit]

    g = load_graph_pickled(graph_path)
    client = get_openai_client(env_path=env_path)

    expected_docs = sorted({fn for q in questions for fn in (q.get("source_files") or []) if str(fn).strip()})
    covered_docs = sorted(
        {
            str(d.get("source_file", "")).strip()
            for _, _, d in g.edges(data=True)
            if str(d.get("source_file", "")).strip()
        }
    )
    missing_in_graph = [fn for fn in expected_docs if fn not in set(covered_docs)]

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)

    flat_sys = (
        "Answer the question using ONLY the provided retrieved context excerpts. "
        "If context is insufficient, say you lack information—do NOT invent policy details."
    )

    totals = {"n": 0, "flat_halluc": 0, "graph_halluc": 0, "both_ok": 0, "flat_hall_graph_ok": 0}

    csv_fields = [
        "id",
        "difficulty",
        "question_type",
        "question",
        "gold_answer",
        "flat_answer",
        "graph_answer",
        "flat_correct",
        "graph_correct",
        "flat_hallucinates",
        "graph_hallucinates",
        "flat_usage_total_tokens",
        "graph_usage_total_tokens",
        "judge_usage_total_tokens",
        "elapsed_s_question",
        "showcase_flat_halluc_graph_ok",
    ]

    started = time.time()
    with out_csv.open("w", newline="", encoding="utf-8") as fcsv, out_jsonl.open("w", encoding="utf-8") as fjl:
        writer = csv.DictWriter(fcsv, fieldnames=csv_fields)
        writer.writeheader()

        for item in questions:
            qid = str(item.get("id", ""))
            qtext = str(item.get("question", "")).strip()
            gold = str(item.get("gold_answer", "")).strip()
            expected_facts = [str(x).strip() for x in (item.get("expected_facts", []) or []) if str(x).strip()]
            dif = str(item.get("difficulty", "")).strip()
            qtype = str(item.get("question_type", "")).strip()
            src_files = [str(x).strip() for x in (item.get("source_files", []) or []) if str(x).strip()]

            tq0 = time.time()
            chunks = load_chunks_for_files(
                docs_dir,
                filenames=src_files if src_files else [p.name for p in sorted(docs_dir.glob("*.txt"))],
                target_chars=args.target_chars,
                overlap_chars=args.overlap_chars,
            )
            index = build_tf_idf_index(chunks)

            hits = cosine_top_k(index, qtext, k=args.top_k)
            flat_ctx = format_context_snippets([h[1] for h in hits])

            flat_answer, u_flat = answer_with_context(
                client=client,
                model=args.model,
                question=qtext,
                context=flat_ctx,
                system=flat_sys,
            )

            graph = answer_with_graphrag(client=client, model=args.model, g=g, question=qtext)
            graph_answer = graph.answer
            graph_ctx = graph.context

            verdict, u_judge = judge_answers(
                client=client,
                model=args.model,
                question=qtext,
                gold_answer=gold,
                expected_facts=expected_facts,
                flat_answer=flat_answer,
                graph_answer=graph_answer,
            )

            flat_v = verdict.get("flat") if isinstance(verdict, dict) else {}
            graph_v = verdict.get("graph") if isinstance(verdict, dict) else {}
            fc = flat_v.get("correct") if isinstance(flat_v, dict) else None
            gc = graph_v.get("correct") if isinstance(graph_v, dict) else None
            fh = bool(flat_v.get("hallucinates")) if isinstance(flat_v, dict) else False
            gh = bool(graph_v.get("hallucinates")) if isinstance(graph_v, dict) else False

            showcase = fh and (not gh) and (gc == 2) and (fc != 2)

            record = {
                "id": qid,
                "difficulty": dif,
                "question_type": qtype,
                "question": qtext,
                "gold_answer": gold,
                "flat_answer": flat_answer,
                "graph_answer": graph_answer,
                "flat_correct": fc if isinstance(fc, int) else "",
                "graph_correct": gc if isinstance(gc, int) else "",
                "flat_hallucinates": fh,
                "graph_hallucinates": gh,
                "flat_usage_total_tokens": (u_flat or {}).get("total_tokens", ""),
                "graph_usage_total_tokens": (graph.usage or {}).get("total_tokens", ""),
                "judge_usage_total_tokens": (u_judge or {}).get("total_tokens", ""),
                "elapsed_s_question": time.time() - tq0,
                "showcase_flat_halluc_graph_ok": showcase,
            }
            writer.writerow(record)

            fjl.write(
                json.dumps(
                    {
                        **record,
                        "flat_context": flat_ctx,
                        "graph_context": graph_ctx,
                        "judge_verdict": verdict,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

            totals["n"] += 1
            totals["flat_halluc"] += 1 if fh else 0
            totals["graph_halluc"] += 1 if gh else 0
            totals["both_ok"] += 1 if (fc == 2 and gc == 2) else 0
            totals["flat_hall_graph_ok"] += 1 if showcase else 0

    summary = {
        "elapsed_s_total": time.time() - started,
        "graph_edge_source_files": covered_docs,
        "benchmark_expected_source_files": expected_docs,
        "missing_benchmark_docs_in_graph_edges": missing_in_graph,
        **totals,
    }
    (repo_root / "artifacts" / "step4_eval_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
