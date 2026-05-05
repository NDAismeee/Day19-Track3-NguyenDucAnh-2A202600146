from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TextChunk:
    chunk_id: str
    text: str


def chunk_text(text: str, target_chars: int = 1400, overlap_chars: int = 200) -> list[TextChunk]:
    s = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not s:
        return []

    paras: list[str] = []
    buf: list[str] = []
    for line in s.split("\n"):
        if line.strip() == "":
            if buf:
                paras.append("\n".join(buf).strip())
                buf = []
            continue
        buf.append(line.rstrip())
    if buf:
        paras.append("\n".join(buf).strip())

    chunks: list[str] = []
    cur = ""
    for p in paras:
        candidate = (cur + "\n\n" + p).strip() if cur else p
        if len(candidate) <= target_chars:
            cur = candidate
            continue
        if cur:
            chunks.append(cur)
        if len(p) <= target_chars:
            cur = p
        else:
            start = 0
            while start < len(p):
                end = min(len(p), start + target_chars)
                chunks.append(p[start:end].strip())
                if end >= len(p):
                    break
                start = max(0, end - overlap_chars)
            cur = ""
    if cur:
        chunks.append(cur)

    return [TextChunk(chunk_id=f"c{idx:04d}", text=t) for idx, t in enumerate(chunks, start=1)]

