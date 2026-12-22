"""3.6: synthetic graphs carry the intended labels; GraphWave gives structurally equivalent nodes the same vector;
gensim node2vec is deterministic."""
import numpy as np
import torch
from torch_geometric.utils import homophily

from thesis_embeddings.structural import graphwave, structural_features
from thesis_embeddings.synthetic import barbells, graph_suite, sbm, shapes_on_cycle
from thesis_embeddings.walks import node2vec_gensim


def test_sbm_hits_target_homophily():
    for h in (0.9, 0.3):
        d = sbm(4, 125, 8, h, seed=0)
        assert abs(float(homophily(d.edge_index, d.y, method="edge")) - h) < 0.05


def test_role_labels():
    d = shapes_on_cycle(["house"] * 10, 30, seed=0)
    counts = dict(zip(d.role_names, torch.bincount(d.y).tolist()))
    assert counts["cycle"] == 20 and counts["cycle_house"] == 10 and counts["house_roof"] == 10
    b = barbells(2, 5, 4, seed=0)
    counts = dict(zip(b.role_names, torch.bincount(b.y).tolist()))
    assert counts == {"clique": 16, "clique_bridge": 4, "path_d1": 4, "path_d2": 4}


def test_suite_is_seeded():
    a, b = graph_suite(3)["shapes_mixed_perturbed"][1], graph_suite(3)["shapes_mixed_perturbed"][1]
    assert torch.equal(a.edge_index, b.edge_index)


def test_graphwave_is_structural():
    """In unperturbed barbells, nodes with the same role are automorphic, so their GraphWave vectors match; nodes
    with different roles differ."""
    b = barbells(2, 5, 4, seed=0)
    X, y = graphwave(b), b.y.numpy()
    for c in range(len(b.role_names)):
        assert np.allclose(X[y == c], X[y == c][0], atol=1e-8)
    assert not np.allclose(X[y == 0][0], X[y == 1][0])
    assert structural_features(b).shape == (b.num_nodes, 7)


def test_node2vec_gensim_deterministic():
    d = shapes_on_cycle(["star"] * 4, 12, seed=0)
    a = node2vec_gensim(d.edge_index, d.num_nodes, 1.0, 4.0, seed=1, dim=8, walks_per_node=2, walk_length=10)
    assert np.array_equal(a, node2vec_gensim(d.edge_index, d.num_nodes, 1.0, 4.0, seed=1, dim=8, walks_per_node=2,
                                             walk_length=10))


def test_property_graph_hits_targets():
    """3.9: each knob moves its own measured property (others roughly fixed)."""
    from thesis_embeddings.synthetic import graph_properties, property_graph
    base = graph_properties(property_graph(0))
    assert abs(base["edge_homophily"] - 0.7) < 0.03 and base["avg_degree"] == 8.0
    assert graph_properties(property_graph(0, homophily=0.2))["edge_homophily"] < 0.25
    assert graph_properties(property_graph(0, avg_degree=16))["avg_degree"] == 16.0
    assert graph_properties(property_graph(0, degree_sigma=1.5))["degree_cv"] > 3 * base["degree_cv"]
    tri = graph_properties(property_graph(0, triangle_frac=0.6))
    assert tri["clustering"] > 5 * base["clustering"] and tri["edge_homophily"] > 0.6
    assert graph_properties(property_graph(0, feature_signal=0.0))["feature_separation"] < 0.01
    assert torch.equal(property_graph(3).edge_index, property_graph(3).edge_index)
