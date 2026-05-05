from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path


_TOKEN_RE = re.compile(r"[A-Za-zÀ-ỹ0-9]+")


def tokenize(text: str) -> list[str]:
    return [t.casefold() for t in _TOKEN_RE.findall(text or "")]


def l2_normalize(vec: dict[str, float]) -> dict[str, float]:
    denom = math.sqrt(sum(v * v for v in vec.values()))
    if denom == 0.0:
        return {}
    return {k: v / denom for k, v in vec.items()}


@dataclass(frozen=True)
class Chunk:
    doc_id: str
    chunk_id: str
    file_name: str
    text: str


@dataclass
class TfIdfFlatIndex:
    docs: list[Chunk]
    doc_vectors: list[dict[str, float]]
    idf: dict[str, float]


def iter_chunks_from_docs_folder(docs_dir: Path, target_chars: int = 1400, overlap_chars: int = 200) -> list[Chunk]:
    from graphrag_step1.text_utils import chunk_text

    chunks: list[Chunk] = []
    for fp in sorted(docs_dir.glob("*.txt")):
        text = fp.read_text(encoding="utf-8", errors="ignore")
        for ch in chunk_text(text, target_chars=target_chars, overlap_chars=overlap_chars):
            cid = f"{fp.name}::{ch.chunk_id}"
            chunks.append(
                Chunk(
                    doc_id=fp.name,
                    chunk_id=cid,
                    file_name=fp.name,
                    text=ch.text,
                )
            )
    return chunks


def build_tf_idf_index(chunks: list[Chunk]) -> TfIdfFlatIndex:
    df = Counter()
    raw_tfs: list[Counter[str]] = []

    for ch in chunks:
        toks = tokenize(ch.text)
        tf = Counter(toks)
        raw_tfs.append(tf)
        for term in tf.keys():
            df[term] += 1

    n_docs = max(1, len(chunks))
    idf: dict[str, float] = {t: math.log((1.0 + n_docs) / (1.0 + df[t])) + 1.0 for t in df}

    doc_vectors: list[dict[str, float]] = []
    for tf in raw_tfs:
        vec = {t: float(c) * idf[t] for t, c in tf.items() if t in idf}
        doc_vectors.append(l2_normalize(vec))

    return TfIdfFlatIndex(docs=list(chunks), doc_vectors=doc_vectors, idf=idf)


def query_vector(index: TfIdfFlatIndex, query: str) -> dict[str, float]:
    tf = Counter(tokenize(query))
    vec = {t: float(c) * index.idf[t] for t, c in tf.items() if t in index.idf}
    return l2_normalize(vec)


def cosine_top_k(index: TfIdfFlatIndex, query: str, k: int) -> list[tuple[float, Chunk]]:
    qvec = query_vector(index, query)
    if not qvec:
        return [(0.0, ch) for ch in index.docs[:k]]

    hits: list[tuple[float, Chunk]] = []
    for dv, ch in zip(index.doc_vectors, index.docs):
        score = 0.0
        if len(qvec) <= len(dv):
            for t, qw in qvec.items():
                dw = dv.get(t)
                if dw:
                    score += qw * dw
        else:
            for t, dw in dv.items():
                qw = qvec.get(t)
                if qw:
                    score += qw * dw
        hits.append((score, ch))

    hits.sort(key=lambda x: -x[0])
    return hits[: max(1, k)]


def format_context_snippets(snips: list[Chunk]) -> str:
    parts: list[str] = []
    for ch in snips:
        parts.append(f"[{ch.chunk_id}] {ch.text}".strip())
    return "\n\n".join(parts).strip()


def load_chunks_for_files(docs_dir: Path, filenames: list[str], target_chars: int, overlap_chars: int) -> list[Chunk]:
    out: list[Chunk] = []
    for fn in filenames:
        fp = docs_dir / fn
        if not fp.exists():
            continue
        text = fp.read_text(encoding="utf-8", errors="ignore")
        from graphrag_step1.text_utils import chunk_text

        for ch in chunk_text(text, target_chars=target_chars, overlap_chars=overlap_chars):
            cid = f"{fp.name}::{ch.chunk_id}"
            out.append(Chunk(doc_id=fp.name, chunk_id=cid, file_name=fp.name, text=ch.text))
    return out
