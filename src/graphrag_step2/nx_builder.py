from __future__ import annotations

import json
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import networkx as nx


_WS_RE = re.compile(r"\s+")


def canonicalize_entity(name: str) -> str:
    s = (name or "").strip()
    s = _WS_RE.sub(" ", s)
    return s.casefold()


@dataclass(frozen=True)
class TripleWithProvenance:
    subject: str
    predicate: str
    object: str
    source_file: str
    chunk_id: str


def iter_triples_from_step1_jsonl(path: Path) -> list[TripleWithProvenance]:
    triples: list[TripleWithProvenance] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            source_file = str(rec.get("source_file", ""))
            chunk_id = str(rec.get("chunk_id", ""))
            for t in rec.get("triples", []) or []:
                s = str(t.get("subject", "")).strip()
                p = str(t.get("predicate", "")).strip()
                o = str(t.get("object", "")).strip()
                if not s or not p or not o:
                    continue
                triples.append(
                    TripleWithProvenance(
                        subject=s,
                        predicate=p,
                        object=o,
                        source_file=source_file,
                        chunk_id=chunk_id,
                    )
                )
    return triples


def build_nx_graph(triples: list[TripleWithProvenance]) -> nx.MultiDiGraph:
    g = nx.MultiDiGraph()

    canon_to_display: dict[str, str] = {}
    canon_to_id: dict[str, str] = {}
    id_counter = 0

    def get_node_id(display: str) -> str:
        nonlocal id_counter
        canon = canonicalize_entity(display)
        if canon in canon_to_id:
            return canon_to_id[canon]
        id_counter += 1
        node_id = f"n{id_counter:06d}"
        canon_to_id[canon] = node_id
        canon_to_display[canon] = display.strip()
        g.add_node(node_id, name=canon_to_display[canon], canonical=canon)
        return node_id

    edge_key_counts: dict[tuple[str, str, str], int] = defaultdict(int)

    for t in triples:
        sid = get_node_id(t.subject)
        oid = get_node_id(t.object)
        pred = t.predicate.strip()

        key_base = (sid, oid, pred)
        edge_key_counts[key_base] += 1
        ek = str(edge_key_counts[key_base])

        g.add_edge(
            sid,
            oid,
            key=ek,
            predicate=pred,
            source_file=t.source_file,
            chunk_id=t.chunk_id,
        )

    return g


def graph_stats(g: nx.MultiDiGraph) -> dict:
    pred_counts: dict[str, int] = defaultdict(int)
    source_counts: dict[str, int] = defaultdict(int)
    for _, _, _, data in g.edges(keys=True, data=True):
        pred_counts[str(data.get("predicate", ""))] += 1
        source_counts[str(data.get("source_file", ""))] += 1

    return {
        "nodes": g.number_of_nodes(),
        "edges": g.number_of_edges(),
        "predicate_counts": dict(sorted(pred_counts.items(), key=lambda x: (-x[1], x[0]))),
        "source_file_edge_counts": dict(sorted(source_counts.items(), key=lambda x: (-x[1], x[0]))),
    }

