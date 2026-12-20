"""Roadmap 2.3: tiny-graph smoke test (2 epochs, right shapes) and the node2vec p/q check."""
import numpy as np
import pytest
import torch
from torch_geometric.datasets import KarateClub
from torch_geometric.nn import Node2Vec

from thesis_embeddings.models import graphsage_supervised, graphsage_unsup_snapshots, node2vec_snapshots
from thesis_embeddings.pipeline import METHODS, run_cora
from thesis_embeddings.splits import make_splits


@pytest.fixture(scope="module")
def karate():
    d = KarateClub()[0]
    n = d.num_nodes
    for name, (a, b) in {"train": (0, 12), "val": (12, 22), "test": (22, 34)}.items():
        m = torch.zeros(n, dtype=torch.bool); m[a:b] = True
        setattr(d, f"{name}_mask", m)
    return d


def test_embedding_shapes(karate):
    n2v = node2vec_snapshots(karate, seed=0, epochs=2, eval_every=1)
    sage = graphsage_unsup_snapshots(karate, seed=0, epochs=2, eval_every=1)
    assert set(n2v) == {1, 2} and n2v[2].shape == (34, 128)
    assert set(sage) == {1, 2} and sage[2].shape == (34, 32)
    assert np.isfinite(n2v[2]).all() and np.isfinite(sage[2]).all()


def test_supervised_graphsage_runs(karate):
    masks = make_splits(karate, seed=0, scheme="public")
    r = graphsage_supervised(karate, masks, seed=0, max_epochs=2, patience=1)
    assert 0 <= r["accuracy"] <= 1 and r["selected_epoch"] in (1, 2)


def test_pipeline_end_to_end(karate):
    rows = run_cora(karate, seed=0, schemes=["public", "random_60_20_20"], n2v_epochs=2, log=lambda m: None)
    assert {r["method"] for r in rows} == set(METHODS)
    assert {r["metric"] for r in rows} == {"accuracy", "val_accuracy"}
    assert all(0 <= r["value"] <= 1 for r in rows)


def _step_kinds(walks, edge_set):
    """Second-order step types (node2vec paper): return to t, stay at distance 1 from t, or move outward."""
    ret = same = out = 0
    for w in walks.tolist():
        for t, v, x in zip(w, w[1:], w[2:]):
            if x == t:
                ret += 1
            elif (t, x) in edge_set:
                same += 1
            else:
                out += 1
    total = ret + same + out
    return ret / total, same / total, out / total


def test_node2vec_q_changes_walks(karate):
    """q < 1 should push walks outward (DFS-like), q > 1 keep them local (BFS-like).

    PyG 2.8.1 + pyg-lib 0.7.0 refuse q != 1 ("Uniform sampling required for now"); then this is an expected failure
    and biased walks need PecanPy or our own walker (CLAUDE.md). If a future PyG supports it, the real check runs.
    """
    ei = karate.edge_index
    edges = set(map(tuple, ei.t().tolist()))
    start = torch.arange(karate.num_nodes).repeat(50)
    fractions = {}
    for q in (0.25, 4.0):
        torch.manual_seed(0)
        model = Node2Vec(ei, embedding_dim=8, walk_length=20, context_size=20, p=1.0, q=q)
        try:
            walks = model.pos_sample(start)
        except RuntimeError as err:
            pytest.xfail(f"PyG Node2Vec does not support q={q}: {err}")
        fractions[q] = _step_kinds(walks, edges)
    assert fractions[0.25][2] > fractions[4.0][2] + 0.1      # more outward steps with small q
