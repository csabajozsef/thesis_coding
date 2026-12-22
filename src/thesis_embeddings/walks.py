"""Second-order (biased) node2vec random walks, because PyG's Node2Vec only samples p = q = 1 (CLAUDE.md tech notes).

From the previous node t and current node v, the next node x is drawn with unnormalised weight
1/p if x == t (return), 1 if x is a neighbour of t (stay close), 1/q otherwise (move outward)
(Grover & Leskovec 2016). Sampling is by rejection, vectorised over all walks; torch's RNG is used, so
``utils.set_seed`` makes it reproducible.
"""
from __future__ import annotations

import torch
from torch import Tensor
from torch_geometric.nn import Node2Vec


def biased_random_walk(rowptr: Tensor, col: Tensor, start: Tensor, walk_length: int, p: float = 1.0,
                       q: float = 1.0) -> Tensor:
    """Walks of ``walk_length`` steps from every node in ``start``: shape [len(start), walk_length + 1].
    Same signature and output as PyG's ``random_walk_fn``. A node without neighbours stays where it is."""
    n = rowptr.numel() - 1
    deg = rowptr[1:] - rowptr[:-1]
    row = torch.repeat_interleave(torch.arange(n), deg)
    keys = row * n + col                        # sorted edge keys (CSR rows sorted, cols sorted within rows)
    keys, _ = keys.sort()
    w_return, w_out, w_max = 1.0 / p, 1.0 / q, max(1.0 / p, 1.0, 1.0 / q)

    def uniform_neighbour(v: Tensor) -> Tensor:
        d = deg[v]
        pick = rowptr[v] + (torch.rand(v.numel()) * d).long().clamp(max=(d - 1).clamp(min=0))
        return torch.where(d > 0, col[pick.clamp(max=col.numel() - 1)], v)

    def adjacent(a: Tensor, b: Tensor) -> Tensor:
        k = a * n + b
        i = torch.searchsorted(keys, k).clamp(max=keys.numel() - 1)
        return keys[i] == k

    walk = [start, uniform_neighbour(start)]
    for _ in range(walk_length - 1):
        t, v = walk[-2], walk[-1]
        nxt = torch.empty_like(v)
        todo = torch.arange(v.numel())
        while todo.numel():
            x = uniform_neighbour(v[todo])
            tt = t[todo]
            w = torch.where(x == tt, torch.full_like(x, 0, dtype=torch.float) + w_return,
                            torch.where(adjacent(tt, x), torch.ones(x.numel()), torch.full((x.numel(),), w_out)))
            ok = (torch.rand(x.numel()) * w_max < w) | (deg[v[todo]] == 0)
            nxt[todo[ok]] = x[ok]
            todo = todo[~ok]
        walk.append(nxt)
    return torch.stack(walk, dim=1)


class BiasedNode2Vec(Node2Vec):
    """PyG Node2Vec (same skip-gram model and loss) whose walks come from ``biased_random_walk`` when p or q != 1;
    at p = q = 1 PyG's own uniform sampler is kept, so default results are unchanged."""

    def __init__(self, edge_index: Tensor, p: float = 1.0, q: float = 1.0, **kwargs):
        super().__init__(edge_index, p=1.0, q=1.0, **kwargs)
        self.p, self.q = p, q
        if p != 1.0 or q != 1.0:
            self.random_walk_fn = biased_random_walk


def node2vec_gensim(edge_index: Tensor, num_nodes: int, p: float, q: float, seed: int, dim: int = 64,
                    walks_per_node: int = 10, walk_length: int = 80, window: int = 10, epochs: int = 1):
    """node2vec as in the original paper and PecanPy: walks from ``biased_random_walk`` (all at once), then gensim
    skip-gram with negative sampling. One thread, deterministic for a given seed (gensim's per-word init hash is
    replaced by a stable one, so PYTHONHASHSEED does not matter). Returns a float32 array [num_nodes, dim]."""
    import zlib

    import numpy as np
    from gensim.models import Word2Vec
    from torch_geometric.utils import sort_edge_index

    from .utils import set_seed

    set_seed(seed)
    row, col = sort_edge_index(edge_index, num_nodes=num_nodes)
    rowptr = torch.zeros(num_nodes + 1, dtype=torch.long)
    rowptr[1:] = torch.bincount(row, minlength=num_nodes).cumsum(0)
    start = torch.arange(num_nodes).repeat(walks_per_node)
    start = start[torch.randperm(start.numel())]
    walks = biased_random_walk(rowptr, col, start, walk_length, p, q).tolist()
    sentences = [[str(v) for v in w] for w in walks]
    model = Word2Vec(sentences, vector_size=dim, window=window, sg=1, negative=5, min_count=0, workers=1,
                     epochs=epochs, seed=seed, hashfxn=lambda s: zlib.crc32(s.encode()))
    return np.stack([model.wv[str(v)] for v in range(num_nodes)]).astype(np.float32)
