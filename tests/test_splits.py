"""Roadmap 1.5: split masks are disjoint; the random scheme covers every node and is stratified and seeded."""
import pytest
import torch
from torch_geometric.datasets import KarateClub

from thesis_embeddings.splits import SCHEMES, make_splits


@pytest.fixture(scope="module")
def data():
    d = KarateClub()[0]
    n = d.num_nodes                     # give Karate Club Planetoid-style public masks for the test
    d.train_mask = torch.zeros(n, dtype=torch.bool); d.train_mask[:8] = True
    d.val_mask = torch.zeros(n, dtype=torch.bool); d.val_mask[8:16] = True
    d.test_mask = torch.zeros(n, dtype=torch.bool); d.test_mask[16:30] = True
    return d


@pytest.mark.parametrize("scheme", SCHEMES)
def test_masks_disjoint(data, scheme):
    m = make_splits(data, seed=0, scheme=scheme)
    assert not (m["train"] & m["val"]).any()
    assert not (m["train"] & m["test"]).any()
    assert not (m["val"] & m["test"]).any()


def test_random_split_covers_all_nodes_and_is_seeded(data):
    a = make_splits(data, seed=0, scheme="random_60_20_20")
    assert (a["train"] | a["val"] | a["test"]).all()
    assert torch.equal(a["test"], make_splits(data, seed=0, scheme="random_60_20_20")["test"])
    assert not torch.equal(a["test"], make_splits(data, seed=1, scheme="random_60_20_20")["test"])


def test_random_split_is_stratified(data):
    m = make_splits(data, seed=0, scheme="random_60_20_20")
    for c in data.y.unique():
        assert (data.y[m["train"]] == c).any()


def test_public_split_uses_dataset_masks(data):
    m = make_splits(data, seed=123, scheme="public")
    assert torch.equal(m["train"], data.train_mask) and torch.equal(m["test"], data.test_mask)


def test_unknown_scheme(data):
    with pytest.raises(ValueError):
        make_splits(data, seed=0, scheme="80_20")


def test_select_on_val_uses_validation_and_prefers_earliest_tie():
    """Epoch choice must look only at validation accuracy; on ties take the earliest epoch."""
    import numpy as np
    from thesis_embeddings.models import select_on_val
    y = np.array([0, 1] * 10)
    masks = {k: torch.zeros(20, dtype=torch.bool) for k in ("train", "val", "test")}
    masks["train"][:10] = True; masks["val"][10:16] = True; masks["test"][16:] = True
    good = np.c_[y, 1 - y].astype(float)                   # perfectly separable on every node
    bad = np.random.default_rng(0).normal(size=(20, 2))
    test_only = bad.copy(); test_only[16:] = good[16:]      # looks great on test, noise on train/val
    epoch, X, curve = select_on_val({1: test_only, 2: good, 3: good.copy()}, y, masks)
    assert epoch == 2 and curve[2] == 1.0


def test_public_split_with_several_fixed_splits():
    """2-D masks (HeterophilousGraphDataset): seed s uses column s % k."""
    import torch
    from torch_geometric.data import Data
    from thesis_embeddings.splits import make_splits
    n, k = 20, 3
    cols = [torch.randperm(n, generator=torch.Generator().manual_seed(i)) for i in range(k)]
    mk = lambda lo, hi: torch.stack([torch.isin(torch.arange(n), c[lo:hi]) for c in cols], dim=1)
    data = Data(y=torch.arange(n) % 2, num_nodes=n, train_mask=mk(0, 10), val_mask=mk(10, 15), test_mask=mk(15, 20))
    for seed in (0, 1, 4):
        m = make_splits(data, seed, "public")
        assert torch.equal(m["train"], data.train_mask[:, seed % k]) and torch.equal(m["test"], data.test_mask[:, seed % k])
