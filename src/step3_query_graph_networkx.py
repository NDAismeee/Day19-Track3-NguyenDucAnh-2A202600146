from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from graphrag_step1.openai_client import get_openai_client
from graphrag_step3.graph_query import answer_with_graphrag, load_graph_pickled


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--graph", type=Path, default=Path("artifacts/graph_nx.gpickle"))
    parser.add_argument("--env-path", type=Path, default=Path(".env"))
    parser.add_argument("--model", type=str, default="gpt-4o-mini")
    parser.add_argument("--question", type=str, default="")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    graph_path = (repo_root / args.graph).resolve()
    env_path = (repo_root / args.env_path).resolve()

    if not graph_path.exists():
        raise SystemExit(f"Graph not found: {graph_path}")

    g = load_graph_pickled(graph_path)
    client = get_openai_client(env_path=env_path)

    if args.question.strip():
        q = args.question.strip().rstrip("\\").strip()
    else:
        q = input("Question: ").strip()
        if not q:
            raise SystemExit("Empty question.")

    result = answer_with_graphrag(client=client, model=args.model, g=g, question=q)
    payload = {
        "question": q,
        "model": args.model,
        "seeds": result.seeds,
        "elapsed_s": result.elapsed_s,
        "usage": result.usage,
        "context": result.context,
        "answer": result.answer,
    }
    reconf = getattr(sys.stdout, "reconfigure", None)
    if callable(reconf):
        reconf(encoding="utf-8", errors="replace")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
