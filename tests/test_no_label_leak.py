"""CLAUDE.md: "Any feature computed from labels may only use labels of training nodes. There is a test for this."

Scramble every non-training label; nothing computed from labels may change. The thesis's old feature must change
(otherwise this test could not detect a leak).
"""
import numpy as np
import pandas as pd
import pytest
import torch
from torch_geometric.datasets import KarateClub

from thesis_embeddings.features import train_neighbor_label_distribution
from thesis_embeddings.label_methods import correct_and_smooth, label_propagation
from thesis_embeddings.legacy_protocol import legacy_split_masks


@pytest.fixture(scope="module")
def graph():
    data = KarateClub()[0]                      # 34 nodes, 4 classes, ships with PyG (no download)
    train, test = legacy_split_masks(data.y.numpy())
    y_scrambled = data.y.clone()
    gen = torch.Generator().manual_seed(0)
    num_classes = int(data.y.max()) + 1
    y_scrambled[test] = (data.y[test] + torch.randint(1, num_classes, (int(test.sum()),), generator=gen)) % num_classes
    assert (y_scrambled[test] != data.y[test]).all() and (y_scrambled[train] == data.y[train]).all()
    return data, train, y_scrambled, num_classes


def test_train_neighbor_feature_ignores_test_labels(graph):
    data, train, y2, k = graph
    a = train_neighbor_label_distribution(data.edge_index, data.y, train, k)
    b = train_neighbor_label_distribution(data.edge_index, y2, train, k)
    assert torch.equal(a, b)
    rows = a.sum(dim=1)
    assert torch.all(((rows - 1).abs() < 1e-6) | (rows == 0))      # distributions (or all-zero)


def test_label_propagation_ignores_test_labels(graph):
    data, train, y2, _ = graph
    assert torch.equal(label_propagation(data.edge_index, data.y, train), label_propagation(data.edge_index, y2, train))


def test_correct_and_smooth_ignores_test_labels(graph):
    data, train, y2, _ = graph
    x = data.x.numpy()
    a = correct_and_smooth(x, data.edge_index, data.y, train)
    b = correct_and_smooth(x, data.edge_index, y2, train)
    assert all(torch.equal(i, j) for i, j in zip(a, b))


def test_thesis_feature_did_leak(graph):
    """Sanity check: the old 'mean class id of all neighbours' feature reacts to test labels."""
    data, _, y2, _ = graph
    src, dst = data.edge_index.numpy()
    def old(y):
        s = pd.Series(y.numpy())
        return np.array([s.loc[src[dst == n]].mean() for n in range(data.num_nodes)])
    assert not np.allclose(old(data.y), old(y2))


def test_legacy_masks_partition_all_nodes(graph):
    data, train, _, _ = graph
    _, test = legacy_split_masks(data.y.numpy())
    assert not (train & test).any() and (train | test).all()


def test_legacy_masks_match_the_classifier_split(graph):
    """evaluate_legacy splits the feature matrix itself; it must put exactly the masked training nodes in train."""
    from sklearn.model_selection import train_test_split
    data, train, _, _ = graph
    ids = np.arange(data.num_nodes).reshape(-1, 1)          # feature matrix = node ids, to see where rows go
    ids_train, _, _, _ = train_test_split(ids, data.y.numpy(), test_size=0.2, random_state=42, stratify=data.y.numpy())
    assert set(ids_train.ravel()) == set(np.flatnonzero(train.numpy()))


def test_correct_and_smooth_when_a_class_has_no_training_nodes():
    """Few labels can leave a class without training nodes; C&S must still return one score per class."""
    data = KarateClub()[0]
    train = torch.zeros(data.num_nodes, dtype=torch.bool)
    train[(data.y != 3).nonzero().view(-1)[:10]] = True          # class 3 absent from training
    base, cs = correct_and_smooth(data.x.numpy(), data.edge_index, data.y, train)
    assert base.shape == cs.shape == (data.num_nodes,)
