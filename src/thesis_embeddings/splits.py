"""One split function for everything (CLAUDE.md "fair protocol"): every method gets the same masks."""
from __future__ import annotations

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch import Tensor

SCHEMES = ("public", "random_60_20_20")


def make_splits(data, seed: int, scheme: str) -> dict[str, Tensor]:
    """Return boolean ``train`` / ``val`` / ``test`` masks over all nodes.

    - ``public``: the split shipped with the dataset. Planetoid (Cora: 140 / 500 / 1000 nodes; the remaining 1,068
      nodes are in no split) has one, identical for every seed; only model randomness varies. Datasets that ship
      several fixed splits as 2-D masks [num_nodes, k] (``HeterophilousGraphDataset``: 10 splits of 50/25/25) use
      split ``seed % k``.
    - ``random_60_20_20``: stratified by class, drawn with ``seed``; covers every node.
    """
    n = data.num_nodes
    if scheme == "public":
        if not all(hasattr(data, f"{k}_mask") for k in ("train", "val", "test")):
            raise ValueError("public split needs Planetoid masks on `data`")
        masks = {}
        for k in ("train", "val", "test"):
            m = getattr(data, f"{k}_mask")
            masks[k] = (m[:, seed % m.size(1)] if m.dim() == 2 else m).clone().bool()
    elif scheme == "random_60_20_20":
        y = data.y.cpu().numpy()
        idx = np.arange(n)
        idx_train, idx_rest = train_test_split(idx, train_size=0.6, random_state=seed, stratify=y)
        idx_val, idx_test = train_test_split(idx_rest, test_size=0.5, random_state=seed, stratify=y[idx_rest])
        masks = {}
        for name, ids in (("train", idx_train), ("val", idx_val), ("test", idx_test)):
            m = torch.zeros(n, dtype=torch.bool)
            m[ids] = True
            masks[name] = m
    else:
        raise ValueError(f"unknown split scheme {scheme!r}; choose from {SCHEMES}")
    _check(masks, n)
    return masks


def _check(masks: dict[str, Tensor], n: int) -> None:
    tr, va, te = masks["train"], masks["val"], masks["test"]
    assert tr.numel() == va.numel() == te.numel() == n
    assert not (tr & va).any() and not (tr & te).any() and not (va & te).any(), "split masks overlap"
