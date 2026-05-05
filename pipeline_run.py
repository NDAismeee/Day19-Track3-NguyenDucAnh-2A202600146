from __future__ import annotations

import sys
from pathlib import Path


def _prepend_src_path() -> Path:
    root = Path(__file__).resolve().parent
    src = root / "src"
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))
    return root


def main() -> int:
    _prepend_src_path()
    if len(sys.argv) < 2:
        print(
            "Usage: python pipeline_run.py <index|graph|query|eval> [args...]\n"
            "  index  → python src/step1_index_triples.py …\n"
            "  graph  → python src/step2_build_graph_networkx.py … (Matplotlib: --draw)\n"
            "  query  → python src/step3_query_graph_networkx.py …\n"
            "  eval   → python src/step4_eval_compare_flat_vs_graph.py …",
            file=sys.stderr,
        )
        return 2

    cmd = sys.argv[1].strip().lower()
    argv_rest = sys.argv[2:]
    sys.argv = [sys.argv[0]] + argv_rest

    if cmd == "index":
        from step1_index_triples import main as m

        return m()
    if cmd == "graph":
        from step2_build_graph_networkx import main as m

        return m()
    if cmd == "query":
        from step3_query_graph_networkx import main as m

        return m()
    if cmd == "eval":
        from step4_eval_compare_flat_vs_graph import main as m

        return m()

    print(f"Unknown command: {cmd}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
