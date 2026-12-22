"""Labelled synthetic graphs for the BFS vs DFS experiment (roadmap 3.6).

Two kinds of labels:
- **community** labels: stochastic block model; the label is the block, and ``homophily`` sets the expected share
  of edges inside a block (edge homophily).
- **role** labels: structural position. Small shapes (house, fan, star) hang off a cycle, as in GraphWave (Donnat et
  al., 2018), or barbells (two cliques joined by a path); nodes in the same position share a label, wherever they are
  in the graph. Optional random extra edges perturb the structure without changing the labels.

Every generator returns ``torch_geometric.data.Data`` (undirected ``edge_index``, ``y``, ``role_names``).
"""
from __future__ import annotations

import networkx as nx
import numpy as np
import torch
from torch_geometric.data import Data
from torch_geometric.utils import to_undirected

# shape templates: (number of nodes, edges, role name per node); node 0 attaches to the cycle
HOUSE = (5, [(0, 1), (0, 2), (1, 3), (2, 3), (2, 4), (3, 4)],
         ["house_bottom_attached", "house_bottom", "house_top_attached_side", "house_top", "house_roof"])
FAN = (5, [(0, 1), (0, 2), (0, 3), (0, 4), (1, 2), (2, 3), (3, 4)],
       ["fan_centre", "fan_end", "fan_inner", "fan_inner", "fan_end"])
STAR = (6, [(0, i) for i in range(1, 6)], ["star_centre"] + ["star_leaf"] * 5)
SHAPES = {"house": HOUSE, "fan": FAN, "star": STAR}


def _data(edges: list[tuple[int, int]], roles: list[str], name: str) -> Data:
    names = sorted(set(roles))
    ei = to_undirected(torch.tensor(edges, dtype=torch.long).t().contiguous(), num_nodes=len(roles))
    return Data(edge_index=ei, y=torch.tensor([names.index(r) for r in roles]), num_nodes=len(roles),
                role_names=names, name=name)


def _perturb(edges: list[tuple[int, int]], n: int, fraction: float, rng: np.random.Generator) -> list[tuple[int, int]]:
    """Add round(fraction * |E|) random new edges between distinct, not yet adjacent nodes."""
    have = {tuple(sorted(e)) for e in edges}
    extra = []
    while len(extra) < round(fraction * len(have)):
        a, b = sorted(rng.choice(n, size=2, replace=False).tolist())
        if (a, b) not in have:
            have.add((a, b)); extra.append((a, b))
    return edges + extra


def shapes_on_cycle(shapes: list[str], cycle_len: int, seed: int, perturb: float = 0.0, name: str = "") -> Data:
    """A cycle with the given shapes attached at evenly spaced cycle nodes (shape order shuffled by ``seed``).
    Cycle nodes are labelled ``cycle_<shape>`` where a shape hangs off them, else ``cycle``."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(shapes))
    edges = [(i, (i + 1) % cycle_len) for i in range(cycle_len)]
    roles = ["cycle"] * cycle_len
    step = cycle_len // len(shapes)
    for k, idx in enumerate(order):
        size, sedges, sroles = SHAPES[shapes[idx]]
        base, anchor = len(roles), k * step
        edges += [(base + a, base + b) for a, b in sedges] + [(anchor, base)]
        roles += sroles
        roles[anchor] = f"cycle_{shapes[idx]}"
    if perturb:
        edges = _perturb(edges, len(roles), perturb, rng)
    return _data(edges, roles, name or "shapes")


def barbells(copies: int, clique: int, path: int, seed: int, perturb: float = 0.0, name: str = "barbells") -> Data:
    """``copies`` disjoint barbells (two ``clique``-cliques joined by a ``path``-node path). Roles: clique interior,
    clique node on the path, path node at distance d from the nearer clique."""
    rng = np.random.default_rng(seed)
    edges, roles = [], []
    for _ in range(copies):
        g = nx.barbell_graph(clique, path)
        base = len(roles)
        edges += [(base + a, base + b) for a, b in g.edges()]
        for v in range(g.number_of_nodes()):
            if v < clique - 1 or clique + path + 1 <= v:
                roles.append("clique")
            elif v in (clique - 1, clique + path):
                roles.append("clique_bridge")
            else:
                d = min(v - (clique - 1), clique + path - v)
                roles.append(f"path_d{d}")
    if perturb:
        edges = _perturb(edges, len(roles), perturb, rng)
    return _data(edges, roles, name)


def sbm(blocks: int, block_size: int, avg_degree: float, homophily: float, seed: int, name: str = "") -> Data:
    """Stochastic block model with ``blocks`` equal blocks; a fraction ``homophily`` of the expected edges is inside
    blocks (``1/blocks`` = no community signal)."""
    p_in = avg_degree * homophily / (block_size - 1)
    p_out = avg_degree * (1 - homophily) / ((blocks - 1) * block_size)
    probs = [[p_in if i == j else p_out for j in range(blocks)] for i in range(blocks)]
    g = nx.stochastic_block_model([block_size] * blocks, probs, seed=seed)
    roles = [f"block_{g.nodes[v]['block']}" for v in g.nodes]
    return _data(list(g.edges()), roles, name or f"sbm_h{homophily:g}")


def graph_suite(seed: int) -> dict[str, tuple[str, Data]]:
    """The 3.6 graph set: name -> (kind, Data). Sizes are kept at a few hundred nodes."""
    out = {f"sbm_h{h:g}": ("community", sbm(4, 125, 8, h, seed)) for h in (0.9, 0.7, 0.5, 0.3)}
    out["houses"] = ("role", shapes_on_cycle(["house"] * 40, 120, seed, name="houses"))
    mixed = ["house"] * 15 + ["fan"] * 15 + ["star"] * 15
    out["shapes_mixed"] = ("role", shapes_on_cycle(mixed, 135, seed, name="shapes_mixed"))
    out["shapes_mixed_perturbed"] = ("role", shapes_on_cycle(mixed, 135, seed, perturb=0.05,
                                                             name="shapes_mixed_perturbed"))
    out["barbells"] = ("role", barbells(12, 8, 6, seed))
    return out
