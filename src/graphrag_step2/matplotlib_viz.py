from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx


def draw_knowledge_graph_matplotlib(
    g: nx.MultiDiGraph,
    out_png: Path,
    *,
    max_nodes: int = 120,
    figsize: tuple[float, float] = (14.0, 10.0),
    dpi: int = 200,
    layout_seed: int = 42,
    layout_k: float = 0.7,
) -> None:
    nodes = list(g.nodes())
    if len(nodes) > max_nodes:
        nodes = nodes[:max_nodes]

    sg = g.subgraph(nodes).copy()
    ug = nx.Graph()
    for n, data in sg.nodes(data=True):
        ug.add_node(n, **data)
    for u, v, _k, data in sg.edges(keys=True, data=True):
        pred = str(data.get("predicate", "")).strip()
        if ug.has_edge(u, v):
            existing = str(ug.edges[u, v].get("label", "")).strip()
            merged = pred if not existing else f"{existing}; {pred}"
            ug.edges[u, v]["label"] = merged
        else:
            ug.add_edge(u, v, label=pred)

    plt.figure(figsize=figsize)
    pos = nx.spring_layout(ug, seed=layout_seed, k=layout_k)
    nx.draw_networkx_nodes(
        ug,
        pos,
        node_size=450,
        node_color="#E6F0FF",
        edgecolors="#2B4C7E",
        linewidths=1.0,
    )
    nx.draw_networkx_edges(ug, pos, width=1.0, edge_color="#999999", alpha=0.65)
    node_labels = {n: str(ug.nodes[n].get("name") or n) for n in ug.nodes()}
    nx.draw_networkx_labels(ug, pos, labels=node_labels, font_size=8)
    edge_labels_raw = {e: lbl for e, lbl in nx.get_edge_attributes(ug, "label").items() if str(lbl).strip()}
    if edge_labels_raw:
        edge_labels = {
            e: lbl[:80] + ("..." if len(lbl) > 80 else "") for e, lbl in edge_labels_raw.items()
        }
        nx.draw_networkx_edge_labels(
            ug,
            pos,
            edge_labels=edge_labels,
            font_size=5,
            rotate=False,
            label_pos=0.5,
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.75),
        )
    plt.axis("off")
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_png, dpi=dpi)
    plt.close()
