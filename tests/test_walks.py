"""Roadmap 3.2 / CLAUDE.md: our biased walker (PyG Node2Vec cannot do p, q != 1)."""
import torch
from torch_geometric.datasets import KarateClub
from torch_geometric.nn import Node2Vec

from thesis_embeddings.walks import BiasedNode2Vec, biased_random_walk

from test_smoke import _step_kinds


def _walks(model, reps=50):
    torch.manual_seed(0)
    return model.random_walk_fn(model.rowptr, model.col, torch.arange(model.num_nodes).repeat(reps),
                                model.walk_length, model.p, model.q)


def test_walks_follow_edges_and_have_the_right_shape():
    ei = KarateClub()[0].edge_index
    m = BiasedNode2Vec(ei, p=0.5, q=2.0, embedding_dim=8, walk_length=20, context_size=5)
    w = _walks(m, reps=5)
    edges = set(map(tuple, ei.t().tolist()))
    assert w.shape == (34 * 5, 20)
    assert all((a, b) in edges for row in w.tolist() for a, b in zip(row, row[1:]))


def test_p_q_one_matches_pyg_uniform_walks():
    ei = KarateClub()[0].edge_index
    edges = set(map(tuple, ei.t().tolist()))
    pyg = _step_kinds(_walks(Node2Vec(ei, embedding_dim=8, walk_length=20, context_size=5)), edges)
    m = BiasedNode2Vec(ei, embedding_dim=8, walk_length=20, context_size=5)
    m.random_walk_fn = biased_random_walk                     # force ours at p = q = 1
    ours = _step_kinds(_walks(m), edges)
    assert all(abs(a - b) < 0.02 for a, b in zip(pyg, ours))  # return / stay / outward fractions


def test_q_changes_walks_in_the_expected_direction():
    ei = KarateClub()[0].edge_index
    edges = set(map(tuple, ei.t().tolist()))
    kinds = {q: _step_kinds(_walks(BiasedNode2Vec(ei, q=q, embedding_dim=8, walk_length=20, context_size=5)), edges)
             for q in (0.25, 4.0)}
    assert kinds[0.25][2] > kinds[4.0][2] + 0.1               # small q: more outward (DFS-like) steps
    p_low = _step_kinds(_walks(BiasedNode2Vec(ei, p=0.25, embedding_dim=8, walk_length=20, context_size=5)), edges)
    assert p_low[0] > kinds[4.0][0]                           # small p: more returns


def test_default_keeps_pyg_sampler():
    m = BiasedNode2Vec(KarateClub()[0].edge_index, embedding_dim=8, walk_length=20, context_size=5)
    assert m.random_walk_fn is not biased_random_walk


def test_graphsage_walk_pairs_are_walk_cooccurrences():
    from thesis_embeddings.models import walk_pairs
    ei = KarateClub()[0].edge_index
    torch.manual_seed(0)
    u, v = walk_pairs(ei, 34, walk_length=1)          # one step: every pair must be an edge
    edges = set(map(tuple, ei.t().tolist()))
    assert all((a, b) in edges for a, b in zip(u.tolist(), v.tolist()))
    u, v = walk_pairs(ei, 34, walk_length=5)
    assert (u != v).all() and u.numel() <= 34 * 5
