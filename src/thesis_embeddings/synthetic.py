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


# ---------------------------------------------------------------------------------------------------------------
# 3.9: one generator whose properties can be varied one at a time, with features.

PROPERTY_BASE = dict(n=1000, classes=4, avg_degree=8.0, homophily=0.7, degree_sigma=0.0, triangle_frac=0.0,
                     feature_signal=0.5, feature_dim=32)


def property_graph(seed: int, n: int = 1000, classes: int = 4, avg_degree: float = 8.0, homophily: float = 0.7,
                   degree_sigma: float = 0.0, triangle_frac: float = 0.0, feature_signal: float = 0.5,
                   feature_dim: int = 32) -> Data:
    """Degree-corrected stochastic block model with node features.

    - ``homophily``: each edge joins two nodes of the same class with this probability.
    - ``avg_degree``: n * avg_degree / 2 edges.
    - ``degree_sigma``: node weights theta ~ LogNormal(0, sigma); endpoints are drawn proportional to theta
      (sigma = 0: roughly Poisson degrees; larger: heavier-tailed).
    - ``triangle_frac``: afterwards, this share of edges is rewired to close a triangle (u -> a neighbour of a
      neighbour, of u's class with probability ``homophily``), which raises clustering at a fixed edge count and
      roughly the same homophily.
    - ``feature_signal``: x = feature_signal * mu[y] + N(0, I), with class means mu ~ N(0, I / feature_dim) * sqrt(d)
      scaled to unit norm; 0 = features carry no label information.
    Classes are equal-sized. Target values are not guaranteed: measure the result with ``graph_properties``."""
    rng = np.random.default_rng(seed)
    y = np.arange(n) % classes
    rng.shuffle(y)
    theta = rng.lognormal(0.0, degree_sigma, n) if degree_sigma > 0 else np.ones(n)
    by_class = [np.flatnonzero(y == c) for c in range(classes)]
    p_in_class = [theta[ix] / theta[ix].sum() for ix in by_class]
    m_target = int(round(n * avg_degree / 2))
    edges: set[tuple[int, int]] = set()
    p_all = theta / theta.sum()
    while len(edges) < m_target:
        k = m_target - len(edges)
        u = rng.choice(n, size=k, p=p_all)
        same = rng.random(k) < homophily
        cv = np.where(same, y[u], (y[u] + rng.integers(1, classes, k)) % classes)
        v = np.array([rng.choice(by_class[c], p=p_in_class[c]) for c in cv])
        for a, b in zip(u.tolist(), v.tolist()):
            if a != b:
                edges.add((min(a, b), max(a, b)))
    edges_l = list(edges)
    if triangle_frac > 0:
        adj = [set() for _ in range(n)]
        for a, b in edges_l:
            adj[a].add(b); adj[b].add(a)
        for i in rng.permutation(len(edges_l))[: int(triangle_frac * len(edges_l))]:
            a, b = edges_l[i]
            if len(adj[a]) < 2 or len(adj[b]) < 2:          # keep everyone connected-ish
                continue
            u = a if rng.random() < 0.5 else b
            nbrs = list(adj[u])
            v = nbrs[rng.integers(len(nbrs))]
            cand = [w for w in adj[v] if w != u and w not in adj[u]]
            same_c = [w for w in cand if y[w] == y[u]]                 # keep edge homophily near its target:
            other_c = [w for w in cand if y[w] != y[u]]                # same class with probability `homophily`
            pool = same_c if (rng.random() < homophily and same_c) or not other_c else other_c
            if not pool:
                continue
            w = pool[rng.integers(len(pool))]
            adj[a].discard(b); adj[b].discard(a)
            adj[u].add(w); adj[w].add(u)
            edges_l[i] = (min(u, w), max(u, w))
        edges_l = sorted({(a, b) for a in range(n) for b in adj[a] if a < b})
    mu = rng.normal(size=(classes, feature_dim))
    mu /= np.linalg.norm(mu, axis=1, keepdims=True)
    x = feature_signal * mu[y] * np.sqrt(feature_dim) / 2 + rng.normal(size=(n, feature_dim))
    ei = to_undirected(torch.tensor(edges_l, dtype=torch.long).t().contiguous(), num_nodes=n)
    return Data(x=torch.tensor(x, dtype=torch.float), edge_index=ei, y=torch.tensor(y), num_nodes=n,
                role_names=[f"class_{c}" for c in range(classes)])


def graph_properties(data: Data) -> dict[str, float]:
    """Measured properties: edge homophily, average degree, average clustering, degree coefficient of variation,
    and feature separation (between-class over within-class variance of the features, trace ratio)."""
    from torch_geometric.utils import degree, homophily, to_networkx
    g = to_networkx(data, to_undirected=True)
    deg = degree(data.edge_index[0], data.num_nodes).numpy()
    x, y = data.x.numpy(), data.y.numpy()
    means = np.stack([x[y == c].mean(0) for c in np.unique(y)])
    within = np.mean([x[y == c].var(0).sum() for c in np.unique(y)])
    return {"edge_homophily": float(homophily(data.edge_index, data.y, method="edge")),
            "avg_degree": float(deg.mean()), "clustering": float(nx.average_clustering(g)),
            "degree_cv": float(deg.std() / deg.mean()), "feature_separation": float(means.var(0).sum() / within)}
