from __future__ import annotations

import json
import pickle
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import networkx as nx
from openai import OpenAI


_TOKEN_RE = re.compile(r"[A-Za-zÀ-ỹ0-9@._:+/#-]+")


def _canonicalize_entity(name: str) -> str:
    s = (name or "").strip()
    s = re.sub(r"\s+", " ", s)
    return s.casefold()


def load_graph_pickled(path: Path) -> nx.MultiDiGraph:
    with path.open("rb") as f:
        obj = pickle.load(f)
    if not isinstance(obj, nx.MultiDiGraph):
        raise TypeError(f"Expected MultiDiGraph, got {type(obj)}")
    return obj


def _query_tokens(question: str) -> set[str]:
    return {t.casefold() for t in _TOKEN_RE.findall(question or "")}


def candidate_nodes_by_overlap(g: nx.MultiDiGraph, question: str, max_candidates: int = 40) -> list[str]:
    qtok = _query_tokens(question)
    if not qtok:
        return list(g.nodes())[:max_candidates]

    scored: list[tuple[int, float, str]] = []
    for nid, data in g.nodes(data=True):
        name = str(data.get("name", "")).strip()
        if not name:
            continue

        canon = _canonicalize_entity(name)
        toks = {t.casefold() for t in _TOKEN_RE.findall(name)}
        overlap = sum(1 for t in toks if t in qtok)
        substring_boost = sum(5 for qt in qtok if qt and qt in canon)

        if overlap == 0 and substring_boost == 0:
            continue

        score = overlap * 2 + substring_boost + (0.001 * len(name))
        scored.append((overlap + substring_boost, score, nid))

    scored.sort(key=lambda x: (-x[0], -x[1]))
    uniq: list[str] = []
    for _, __, nid in scored:
        if nid not in uniq:
            uniq.append(nid)
        if len(uniq) >= max_candidates:
            break
    return uniq


def select_seed_nodes_with_llm(
    client: OpenAI,
    model: str,
    question: str,
    candidates: list[str],
    g: nx.MultiDiGraph,
) -> tuple[list[str], dict | None]:
    cand_lines = []
    for nid in candidates:
        name = str(g.nodes[nid].get("name", "")).strip() or nid
        cand_lines.append(f"- NODE_ID={nid} | ENTITY_NAME={name}")
    cand_text = "\n".join(cand_lines)

    SYS = """You choose graph seed nodes for question answering.\n"""
    SYS += (
        'Return STRICT JSON ONLY: {"node_ids":["n000001", "..."]}. '
        "Pick 1-5 NODE_ID values from candidates that best anchor the user's question "
        "(primary entities / concepts)."
    )

    user = f"Question:\n{question}\n\nCandidates (choose only NODE_ID):\n{cand_text}\n"
    resp = client.chat.completions.create(
        model=model,
        temperature=0,
        messages=[{"role": "system", "content": SYS}, {"role": "user", "content": user}],
        response_format={"type": "json_object"},
    )

    parsed = json.loads(resp.choices[0].message.content or "{}")
    usage = getattr(resp.usage, "model_dump", None)
    usage_dict = resp.usage.model_dump() if callable(usage) else None

    ids = parsed.get("node_ids", []) or parsed.get("nodeIds", []) or []
    cleaned: list[str] = []
    for x in ids:
        s = str(x).strip()
        if not s:
            continue
        if s in g and s not in cleaned:
            cleaned.append(s)

    fallback: list[str] = []
    if not cleaned and candidates:
        fallback.append(candidates[0])

    return (cleaned or fallback), usage_dict


def ego_2hop_subgraph(g: nx.MultiDiGraph, seeds: Iterable[str]) -> nx.MultiDiGraph:
    seeds_list = list(seeds)
    if not seeds_list:
        return nx.MultiDiGraph()

    reachable: set[str] = set()
    fringe: set[str] = set(seeds_list)
    for _depth in range(2):
        nxt: set[str] = set()
        for n in fringe:
            if n in g:
                reachable.add(n)
                nxt.update(g.successors(n))
                nxt.update(g.predecessors(n))
        fringe = {x for x in nxt if x in g}
    return g.subgraph(sorted(reachable)).copy()


def textualize_subgraph(sg: nx.MultiDiGraph, max_edges: int = 200) -> str:
    lines: list[str] = []
    seen: set[tuple[str, str, str, str]] = set()

    for u, v, k, data in sg.edges(keys=True, data=True):
        pred = str(data.get("predicate", "")).strip()
        su = str(sg.nodes[u].get("name", u)).strip()
        sv = str(sg.nodes[v].get("name", v)).strip()
        key = (u, v, pred, str(k))
        if key in seen:
            continue
        seen.add(key)
        lines.append(f"- ({su}) -[{pred}]-> ({sv})")
        if len(lines) >= max_edges:
            break

    return "\n".join(lines)


@dataclass(frozen=True)
class GraphRagAnswer:
    answer: str
    seeds: list[str]
    context: str
    usage: dict | None
    elapsed_s: float


def answer_with_graphrag(
    client: OpenAI,
    model: str,
    g: nx.MultiDiGraph,
    question: str,
) -> GraphRagAnswer:
    t0 = time.time()
    cands = candidate_nodes_by_overlap(g, question, max_candidates=40)
    seeds, u1 = select_seed_nodes_with_llm(client, model, question, cands, g)
    sg = ego_2hop_subgraph(g, seeds)
    ctx = textualize_subgraph(sg)

    SYS2 = (
        "You answer questions using ONLY the provided graph facts (triples). "
        "If the facts are insufficient, say you don't have enough information in the graph. "
        "Answer in Vietnamese, concise, and include key numbers/requirements verbatim when present."
    )
    USER2 = f"Question:\n{question}\n\nGraph facts (from 2-hop neighborhood):\n{ctx}\n"
    resp2 = client.chat.completions.create(
        model=model,
        temperature=0,
        messages=[{"role": "system", "content": SYS2}, {"role": "user", "content": USER2}],
    )
    answer = (resp2.choices[0].message.content or "").strip()

    u2 = getattr(resp2.usage, "model_dump", None)
    u2dict = resp2.usage.model_dump() if callable(u2) else None

    usage = None
    if u1 or u2dict:
        usage = {}
        if u1:
            for k in ("prompt_tokens", "completion_tokens", "total_tokens"):
                if isinstance(u1.get(k), int):
                    usage[k] = usage.get(k, 0) + u1[k]
        if u2dict:
            for k in ("prompt_tokens", "completion_tokens", "total_tokens"):
                if isinstance(u2dict.get(k), int):
                    usage[k] = usage.get(k, 0) + u2dict[k]

    return GraphRagAnswer(
        answer=answer,
        seeds=list(seeds),
        context=ctx,
        usage=usage,
        elapsed_s=time.time() - t0,
    )
