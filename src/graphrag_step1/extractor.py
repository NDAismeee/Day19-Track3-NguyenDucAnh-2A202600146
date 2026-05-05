from __future__ import annotations

import json
import time
from dataclasses import dataclass

from openai import OpenAI

from .schema import TripleExtraction


@dataclass(frozen=True)
class ExtractionResult:
    extraction: TripleExtraction
    raw_text: str
    elapsed_s: float
    usage: dict | None


SYSTEM_PROMPT = """You extract knowledge graph triples from internal company policy/FAQ/SOP text (Vietnamese/English mixed).

Return STRICT JSON ONLY with this shape:
{"triples":[{"subject":"...","predicate":"...","object":"..."}, ...]}

Rules:
- predicate must be UPPER_SNAKE_CASE, concise, and consistent.
- subject/object must be short canonical strings (no long sentences).
- Only include facts explicitly stated in the input text.
- Prefer normalizing numeric constraints and time windows (e.g., "5 minutes", "2026-01-01", "2 devices").
- If no valid triples, return {"triples": []}.
"""


def extract_triples(client: OpenAI, model: str, chunk_text: str) -> ExtractionResult:
    t0 = time.time()
    resp = client.chat.completions.create(
        model=model,
        temperature=0,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": chunk_text},
        ],
        response_format={"type": "json_object"},
    )
    elapsed = time.time() - t0
    content = resp.choices[0].message.content or ""
    parsed = json.loads(content)
    extraction = TripleExtraction.model_validate(parsed)
    usage = None
    if getattr(resp, "usage", None) is not None:
        usage = resp.usage.model_dump()
    return ExtractionResult(extraction=extraction, raw_text=content, elapsed_s=elapsed, usage=usage)

