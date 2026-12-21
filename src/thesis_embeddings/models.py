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
from torch_geometric.nn import APPNP, GATConv, GCNConv, GraphSAGE, Node2Vec, SGConv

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


# Supervised baselines (roadmap 3.1), each with its paper's default settings, untuned (tuning is roadmap 3.2).
# Every model is trained by the same loop with the same epoch budget and early stopping on validation accuracy.
SUPERVISED = {
    # name: (description, learning rate, weight decay)
    "graphsage_sup": ("GraphSAGE mean, 64 hidden, 2 layers, dropout 0.5 (thesis appendix)", 0.005, 5e-4),
    "mlp": ("MLP on features only, 64 hidden, 2 layers, dropout 0.5", 0.01, 5e-4),
    "gcn": ("GCN, 16 hidden, 2 layers, dropout 0.5 (Kipf & Welling 2017)", 0.01, 5e-4),
    "gat": ("GAT, 8 heads x 8 hidden, 2 layers, dropout 0.6 (Velickovic et al. 2018)", 0.005, 5e-4),
    "sgc": ("SGC, K = 2 propagation steps + linear layer (Wu et al. 2019)", 0.2, 5e-3),
    "appnp": ("APPNP, MLP 64 hidden + K = 10, alpha = 0.1 (Gasteiger et al. 2019)", 0.01, 5e-3),
}


class _MLP(torch.nn.Module):
    def __init__(self, i, h, o, dropout=0.5):
        super().__init__()
        self.lin1, self.lin2, self.dropout = torch.nn.Linear(i, h), torch.nn.Linear(h, o), dropout

    def forward(self, x, edge_index=None):
        x = F.dropout(x, self.dropout, self.training)
        x = F.relu(self.lin1(x))
        return self.lin2(F.dropout(x, self.dropout, self.training))


class _GCN(torch.nn.Module):
    def __init__(self, i, h, o, dropout=0.5):
        super().__init__()
        self.conv1, self.conv2, self.dropout = GCNConv(i, h), GCNConv(h, o), dropout

    def forward(self, x, edge_index):
        x = F.relu(self.conv1(F.dropout(x, self.dropout, self.training), edge_index))
        return self.conv2(F.dropout(x, self.dropout, self.training), edge_index)


class _GAT(torch.nn.Module):
    def __init__(self, i, h, o, heads=8, dropout=0.6):
        super().__init__()
        self.conv1 = GATConv(i, h, heads=heads, dropout=dropout)
        self.conv2 = GATConv(h * heads, o, heads=1, concat=False, dropout=dropout)
        self.dropout = dropout

    def forward(self, x, edge_index):
        x = F.elu(self.conv1(F.dropout(x, self.dropout, self.training), edge_index))
        return self.conv2(F.dropout(x, self.dropout, self.training), edge_index)


class _SGC(torch.nn.Module):
    def __init__(self, i, o, K=2):
        super().__init__()
        self.conv = SGConv(i, o, K=K, cached=True)

    def forward(self, x, edge_index):
        return self.conv(x, edge_index)


class _APPNP(torch.nn.Module):
    def __init__(self, i, h, o, K=10, alpha=0.1, dropout=0.5):
        super().__init__()
        self.mlp, self.prop = _MLP(i, h, o, dropout), APPNP(K=K, alpha=alpha)

    def forward(self, x, edge_index):
        return self.prop(self.mlp(x), edge_index)


def build_supervised(name: str, num_features: int, num_classes: int) -> torch.nn.Module:
    if name == "graphsage_sup":
        return GraphSAGE(num_features, hidden_channels=64, num_layers=2, out_channels=num_classes, dropout=0.5,
                         aggr="mean")
    if name == "mlp":
        return _MLP(num_features, 64, num_classes)
    if name == "gcn":
        return _GCN(num_features, 16, num_classes)
    if name == "gat":
        return _GAT(num_features, 8, num_classes)
    if name == "sgc":
        return _SGC(num_features, num_classes)
    if name == "appnp":
        return _APPNP(num_features, 64, num_classes)
    raise ValueError(f"unknown supervised model {name!r}; choose from {list(SUPERVISED)}")


def train_supervised(name: str, data, masks: dict[str, Tensor], seed: int, max_epochs: int = 200,
                     patience: int = 50) -> dict:
    """Full-batch training with early stopping on validation accuracy; the best-val weights are restored and
    test is scored once. The same loop and budget for every model in SUPERVISED."""
    set_seed(seed)
    num_classes = int(data.y.max()) + 1
    model = build_supervised(name, data.num_features, num_classes)
    _, lr, wd = SUPERVISED[name]
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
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


def graphsage_supervised(data, masks: dict[str, Tensor], seed: int, max_epochs: int = 200,
                         patience: int = 50) -> dict:
    """Supervised GraphSAGE (thesis settings) = train_supervised("graphsage_sup", ...)."""
    return train_supervised("graphsage_sup", data, masks, seed, max_epochs, patience)
