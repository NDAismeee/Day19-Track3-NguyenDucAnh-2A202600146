from __future__ import annotations

import json

from openai import OpenAI


def answer_with_context(
    client: OpenAI,
    model: str,
    question: str,
    context: str,
    system: str,
) -> tuple[str, dict | None]:
    resp = client.chat.completions.create(
        model=model,
        temperature=0,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": f"Question:\n{question}\n\nContext:\n{context}\n"},
        ],
    )
    text = (resp.choices[0].message.content or "").strip()
    usage = getattr(resp.usage, "model_dump", None)
    u = resp.usage.model_dump() if callable(usage) else None
    return text, u


def judge_answers(
    client: OpenAI,
    model: str,
    question: str,
    gold_answer: str,
    expected_facts: list[str],
    flat_answer: str,
    graph_answer: str,
) -> tuple[dict, dict | None]:
    SYS = """You grade two RAG answers against a Vietnamese internal-policy benchmark.

Return STRICT JSON ONLY with keys:
{
  "flat": {"correct":0|1|2,"hallucinates":true|false,"rationale":"..."},
  "graph": {"correct":0|1|2,"hallucinates":true|false,"rationale":"..."}
}

Definitions:
- correct: 2 = fully satisfies gold_answer facts; 1 = partly; 0 = wrong/insufficient
- hallucinates: true only if it asserts concrete factual details NOT supported by gold_answer + expected_facts, or contradicts them.
  If an answer admits uncertainty/lack-of-information WITHOUT asserting unsupported concrete facts, hallucinates=false even if correctness is low.

IMPORTANT:
- Prefer gold_answer alignment; expected_facts can help disambiguate.
"""

    USER = json.dumps(
        {
            "question": question,
            "gold_answer": gold_answer,
            "expected_facts": expected_facts,
            "flat_answer": flat_answer,
            "graph_answer": graph_answer,
        },
        ensure_ascii=False,
    )

    resp = client.chat.completions.create(
        model=model,
        temperature=0,
        messages=[{"role": "system", "content": SYS}, {"role": "user", "content": USER}],
        response_format={"type": "json_object"},
    )
    parsed = json.loads(resp.choices[0].message.content or "{}")
    usage = getattr(resp.usage, "model_dump", None)
    u = resp.usage.model_dump() if callable(usage) else None
    return parsed, u
