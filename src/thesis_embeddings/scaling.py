"""Runtime scaling on Erdős–Rényi graphs (roadmap 3.4), following CLAUDE.md's runtime rules: fixed thread count,
warm-up, >= 5 repeats, median and IQR, phases timed separately, one factor varied at a time.

Phases per graph:
  n2v_walks       generate one epoch of node2vec walks (positive + negative samples) for every node
  n2v_epoch       one normal node2vec training epoch (walks + skip-gram, thesis settings, PyG loader)
  n2v_skipgram    n2v_epoch - n2v_walks
  sage_full_epoch one full-batch GraphSAGE training step over all nodes
  sage_sampled_epoch one epoch of mini-batches (NeighborLoader, fan-outs 25/10, batch 512) over all nodes
GNN epochs use random features and labels: only the cost is measured, not accuracy.
"""
from __future__ import annotations

import time

import networkx as nx
import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor
from torch_geometric.data import Data
from torch_geometric.loader import NeighborLoader
from torch_geometric.nn import GraphSAGE, Node2Vec

from thesis_embeddings.legacy_protocol import NODE2VEC_PARAMS

PHASES = ["n2v_walks", "n2v_skipgram", "n2v_epoch", "sage_full_epoch", "sage_sampled_epoch"]


def er_graph(n: int, p: float, seed: int) -> Tensor:
    """G(n, p) as an undirected edge_index (both directions), in O(n + m) time (networkx fast_gnp_random_graph)."""
    g = nx.fast_gnp_random_graph(n, p, seed=seed)
    e = torch.tensor(list(g.edges()), dtype=torch.long).t().reshape(2, -1)
    return torch.cat([e, e.flip(0)], dim=1)


def _timed(fn) -> float:
    t0 = time.perf_counter()
    fn()
    return time.perf_counter() - t0


def time_node2vec(edge_index: Tensor, n: int, repeats: int, warmup: int) -> dict[str, list[float]]:
    """Per repeat: a walks-only pass (sampling every batch, results discarded) and a normal training epoch with
    PyG's loader (walks sampled batch by batch, as in real training). skip-gram = epoch - walks. Storing a whole
    epoch of walks first would distort the timing (about 1 GB at n = 10^4)."""
    model = Node2Vec(edge_index, num_nodes=n, **NODE2VEC_PARAMS)
    optimizer = torch.optim.SparseAdam(list(model.parameters()), lr=0.01)
    loader = model.loader(batch_size=128, shuffle=True, num_workers=0)
    out = {"n2v_walks": [], "n2v_epoch": [], "n2v_skipgram": []}

    def walks():
        for b in torch.randperm(n).split(128):
            model.sample(b)

    def epoch():
        for pos, neg in loader:
            optimizer.zero_grad()
            model.loss(pos, neg).backward()
            optimizer.step()

    for r in range(warmup + repeats):
        t_walk, t_epoch = _timed(walks), _timed(epoch)
        if r >= warmup:
            out["n2v_walks"].append(t_walk)
            out["n2v_epoch"].append(t_epoch)
            out["n2v_skipgram"].append(max(t_epoch - t_walk, 0.0))
    return out


def time_graphsage(edge_index: Tensor, n: int, repeats: int, warmup: int, feature_dim: int = 128,
                   num_classes: int = 7) -> dict[str, list[float]]:
    data = Data(x=torch.randn(n, feature_dim), y=torch.randint(0, num_classes, (n,)), edge_index=edge_index,
                num_nodes=n)
    model = GraphSAGE(feature_dim, hidden_channels=64, num_layers=2, out_channels=num_classes, aggr="mean")
    optimizer = torch.optim.Adam(model.parameters(), lr=0.005)
    loader = NeighborLoader(data, num_neighbors=[25, 10], batch_size=512, shuffle=True)

    def full():
        optimizer.zero_grad()
        F.cross_entropy(model(data.x, data.edge_index), data.y).backward()
        optimizer.step()

    def sampled():
        for b in loader:
            optimizer.zero_grad()
            F.cross_entropy(model(b.x, b.edge_index)[: b.batch_size], b.y[: b.batch_size]).backward()
            optimizer.step()

    out = {"sage_full_epoch": [], "sage_sampled_epoch": []}
    model.train()
    for r in range(warmup + repeats):
        tf, ts = _timed(full), _timed(sampled)
        if r >= warmup:
            out["sage_full_epoch"].append(tf)
            out["sage_sampled_epoch"].append(ts)
    return out


def loglog_slope(x, y) -> float:
    """Least-squares slope of log(y) on log(x): the exponent k in y ~ x^k."""
    return float(np.polyfit(np.log(np.asarray(x, float)), np.log(np.asarray(y, float)), 1)[0])
