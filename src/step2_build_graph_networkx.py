from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

from graphrag_step2.matplotlib_viz import draw_knowledge_graph_matplotlib
from graphrag_step2.nx_builder import build_nx_graph, graph_stats, iter_triples_from_step1_jsonl


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--triples-jsonl", type=Path, default=Path("artifacts/step1_triples.jsonl"))
    parser.add_argument("--out-graph", type=Path, default=Path("artifacts/graph_nx.gpickle"))
    parser.add_argument("--out-stats", type=Path, default=Path("artifacts/graph_nx.stats.json"))
    parser.add_argument("--out-png", type=Path, default=Path("artifacts/graph_nx.png"))
    parser.add_argument("--draw", action="store_true")
    parser.add_argument("--max-draw-nodes", type=int, default=120)
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    triples_path = (repo_root / args.triples_jsonl).resolve()
    out_graph = (repo_root / args.out_graph).resolve()
    out_stats = (repo_root / args.out_stats).resolve()
    out_png = (repo_root / args.out_png).resolve()

    if not triples_path.exists():
        raise SystemExit(f"Triples file not found: {triples_path}")

    triples = iter_triples_from_step1_jsonl(triples_path)
    g = build_nx_graph(triples)

    out_graph.parent.mkdir(parents=True, exist_ok=True)
    with out_graph.open("wb") as f:
        pickle.dump(g, f, protocol=pickle.HIGHEST_PROTOCOL)

    stats = graph_stats(g)
    out_stats.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    if args.draw:
        draw_knowledge_graph_matplotlib(g, out_png, max_nodes=args.max_draw_nodes)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
