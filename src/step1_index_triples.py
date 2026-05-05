from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from graphrag_step1.extractor import extract_triples
from graphrag_step1.openai_client import get_openai_client
from graphrag_step1.text_utils import chunk_text


def _iter_input_files(input_dir: Path) -> list[Path]:
    files = []
    for p in input_dir.rglob("*"):
        if p.is_file() and p.suffix.lower() in {".txt", ".md"}:
            files.append(p)
    return sorted(files)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, default=Path("data/docs"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/step1_triples.jsonl"))
    parser.add_argument("--model", type=str, default="gpt-4o-mini")
    parser.add_argument("--env-path", type=Path, default=Path(".env"))
    parser.add_argument("--target-chars", type=int, default=1400)
    parser.add_argument("--overlap-chars", type=int, default=200)
    parser.add_argument("--max-files", type=int, default=0)
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    input_dir = (repo_root / args.input_dir).resolve()
    output_path = (repo_root / args.output).resolve()
    env_path = (repo_root / args.env_path).resolve()

    if not input_dir.exists():
        raise SystemExit(f"Input dir not found: {input_dir}")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    client = get_openai_client(env_path=env_path)

    files = _iter_input_files(input_dir)
    if args.max_files and args.max_files > 0:
        files = files[: args.max_files]

    run_started = time.time()
    stats = {
        "model": args.model,
        "input_dir": str(input_dir),
        "output": str(output_path),
        "files": 0,
        "chunks": 0,
        "triples": 0,
        "elapsed_s": 0.0,
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
    }

    with output_path.open("w", encoding="utf-8") as f:
        for file_path in files:
            text = file_path.read_text(encoding="utf-8", errors="ignore")
            chunks = chunk_text(text, target_chars=args.target_chars, overlap_chars=args.overlap_chars)
            rel_file = str(file_path.relative_to(input_dir))
            stats["files"] += 1

            for ch in chunks:
                result = extract_triples(client=client, model=args.model, chunk_text=ch.text)
                triples = [t.model_dump() for t in result.extraction.triples]

                record = {
                    "source_file": rel_file,
                    "chunk_id": ch.chunk_id,
                    "chunk_text": ch.text,
                    "triples": triples,
                    "model": args.model,
                    "elapsed_s": result.elapsed_s,
                    "usage": result.usage,
                }
                f.write(json.dumps(record, ensure_ascii=False) + "\n")

                stats["chunks"] += 1
                stats["triples"] += len(triples)
                if result.usage:
                    for k in ("prompt_tokens", "completion_tokens", "total_tokens"):
                        if k in result.usage and isinstance(result.usage[k], int):
                            stats["usage"][k] += result.usage[k]

    stats["elapsed_s"] = time.time() - run_started
    summary_path = output_path.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    os.environ.pop("OPENAI_API_KEY", None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

