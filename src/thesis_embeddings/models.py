"""node2vec and GraphSAGE trained under the fair protocol: epochs chosen on validation, never on test.

Unsupervised embeddings (node2vec, unsupervised GraphSAGE) don't see labels while training; a snapshot is taken
every ``eval_every`` epochs and later scored per split by ``select_on_val`` (logistic-regression validation accuracy),
so one training run serves several split schemes. Supervised GraphSAGE early-stops on validation accuracy.
Architectures and learning rates follow the thesis appendix.
"""
from __future__ import annotations

import copy

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor
from torch_geometric.nn import GraphSAGE, Node2Vec

from thesis_embeddings.evaluate import val_accuracy_lr
from thesis_embeddings.legacy_protocol import NODE2VEC_PARAMS, _unsup_loss
from thesis_embeddings.utils import set_seed


def node2vec_snapshots(data, seed: int, epochs: int = 40, eval_every: int = 5) -> dict[int, np.ndarray]:
    """Train PyG Node2Vec (thesis parameters, p = q = 1); return {epoch: embeddings} every ``eval_every`` epochs."""
    set_seed(seed)
    model = Node2Vec(data.edge_index, **NODE2VEC_PARAMS)
    loader = model.loader(batch_size=128, shuffle=True, num_workers=0)
    optimizer = torch.optim.SparseAdam(list(model.parameters()), lr=0.01)
    snaps = {}
    for epoch in range(1, epochs + 1):
        model.train()
        for pos_rw, neg_rw in loader:
            optimizer.zero_grad()
            model.loss(pos_rw, neg_rw).backward()
            optimizer.step()
        if epoch % eval_every == 0 or epoch == epochs:
            snaps[epoch] = model.embedding.weight.detach().cpu().numpy().copy()
    return snaps


def graphsage_unsup_snapshots(data, seed: int, epochs: int = 99, eval_every: int = 3) -> dict[int, np.ndarray]:
    """Full-batch unsupervised GraphSAGE as in the thesis (mean, 64/32, dropout 0.5, lr 0.005, 1-hop loss)."""
    set_seed(seed)
    enc = GraphSAGE(data.num_features, hidden_channels=64, num_layers=2, out_channels=32, dropout=0.5, aggr="mean")
    optimizer = torch.optim.Adam(enc.parameters(), lr=0.005)
    snaps = {}
    for epoch in range(1, epochs + 1):
        enc.train()
        optimizer.zero_grad()
        _unsup_loss(enc(data.x, data.edge_index), data.edge_index).backward()
        optimizer.step()
        if epoch % eval_every == 0 or epoch == epochs:
            enc.eval()
            with torch.no_grad():
                snaps[epoch] = enc(data.x, data.edge_index).cpu().numpy()
    return snaps


def select_on_val(snapshots: dict[int, np.ndarray], y: np.ndarray, masks: dict[str, Tensor]) -> tuple[int, np.ndarray, dict]:
    """Pick the snapshot with the best logistic-regression *validation* accuracy (ties -> earliest epoch)."""
    curve = {ep: val_accuracy_lr(X, y, masks) for ep, X in snapshots.items()}
    best = max(curve, key=lambda ep: (curve[ep], -ep))
    return best, snapshots[best], curve


def graphsage_supervised(data, masks: dict[str, Tensor], seed: int, max_epochs: int = 200,
                         patience: int = 50) -> dict:
    """Supervised GraphSAGE (mean, 64 hidden, 2 layers, dropout 0.5, lr 0.005, wd 5e-4) with early stopping on
    validation accuracy; the best-val weights are restored and test is scored once."""
    set_seed(seed)
    num_classes = int(data.y.max()) + 1
    model = GraphSAGE(data.num_features, hidden_channels=64, num_layers=2, out_channels=num_classes,
                      dropout=0.5, aggr="mean")
    optimizer = torch.optim.Adam(model.parameters(), lr=0.005, weight_decay=5e-4)
    tr, va, te = masks["train"], masks["val"], masks["test"]
    best_val, best_state, best_epoch, waited = -1.0, None, 0, 0
    for epoch in range(1, max_epochs + 1):
        model.train()
        optimizer.zero_grad()
        F.cross_entropy(model(data.x, data.edge_index)[tr], data.y[tr]).backward()
        optimizer.step()
        model.eval()
        with torch.no_grad():
            val = (model(data.x, data.edge_index)[va].argmax(-1) == data.y[va]).float().mean().item()
        if val > best_val:
            best_val, best_state, best_epoch, waited = val, copy.deepcopy(model.state_dict()), epoch, 0
        else:
            waited += 1
            if waited >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        pred = model(data.x, data.edge_index).argmax(-1)
    return {"val_accuracy": best_val, "accuracy": (pred[te] == data.y[te]).float().mean().item(),
            "selected_epoch": best_epoch, "epochs_run": epoch}
