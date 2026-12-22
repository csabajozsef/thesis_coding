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
from torch_geometric.loader import NeighborLoader
from torch_geometric.nn import APPNP, GATConv, GCNConv, GraphSAGE, Node2Vec, SGConv
from torch_geometric.utils import degree, sort_edge_index
from torch_geometric.utils.sparse import index2ptr

from thesis_embeddings.evaluate import val_accuracy_lr
from thesis_embeddings.legacy_protocol import NODE2VEC_PARAMS, _unsup_loss
from thesis_embeddings.utils import set_seed
from thesis_embeddings.walks import BiasedNode2Vec, biased_random_walk


def node2vec_snapshots(data, seed: int, epochs: int = 40, eval_every: int = 5,
                       params: dict | None = None) -> dict[int, np.ndarray]:
    """Train node2vec (thesis parameters, p = q = 1, unless ``params`` overrides walk_length, context_size,
    walks_per_node, p, q or lr); return {epoch: embeddings} every ``eval_every`` epochs. Biased walks (p or q != 1)
    come from ``walks.biased_random_walk``; at p = q = 1 this is exactly PyG's Node2Vec."""
    params = dict(params or {})
    lr = params.pop("lr", 0.01)
    unknown = set(params) - set(NODE2VEC_PARAMS)
    if unknown:
        raise ValueError(f"node2vec: unknown parameters {sorted(unknown)}")
    set_seed(seed)
    model = BiasedNode2Vec(data.edge_index, **{**NODE2VEC_PARAMS, **params})
    loader = model.loader(batch_size=128, shuffle=True, num_workers=0)
    optimizer = torch.optim.SparseAdam(list(model.parameters()), lr=lr)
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


def dgi_snapshots(data, seed: int, epochs: int = 300, eval_every: int = 10, hidden: int = 512,
                  lr: float = 0.001) -> dict[int, np.ndarray]:
    """Deep Graph Infomax (Velickovic et al., ICLR 2019) with the paper's transductive setup: a 1-layer GCN encoder
    with ``hidden`` units and PReLU, summary = sigmoid of the mean node embedding, corruption = shuffled feature rows,
    Adam at ``lr``, full batch. Snapshots every ``eval_every`` epochs; the epoch is chosen on validation by the
    caller (the paper early-stops on the training loss instead)."""
    from torch_geometric.nn import DeepGraphInfomax, GCNConv

    class Encoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv, self.act = GCNConv(data.num_features, hidden), torch.nn.PReLU(hidden)

        def forward(self, x, edge_index):
            return self.act(self.conv(x, edge_index))

    set_seed(seed)
    model = DeepGraphInfomax(hidden, encoder=Encoder(), summary=lambda z, *a, **k: torch.sigmoid(z.mean(dim=0)),
                             corruption=lambda x, edge_index: (x[torch.randperm(x.size(0))], edge_index))
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    snaps = {}
    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        pos, neg, summary = model(data.x, data.edge_index)
        model.loss(pos, neg, summary).backward()
        optimizer.step()
        if epoch % eval_every == 0 or epoch == epochs:
            model.eval()
            with torch.no_grad():
                snaps[epoch] = model(data.x, data.edge_index)[0].cpu().numpy()
    return snaps


def walk_pairs(edge_index: Tensor, num_nodes: int, walk_length: int = 5, walks_per_node: int = 1) -> Tensor:
    """Positive pairs as in the GraphSAGE paper: (start node, node it reaches) along short uniform random walks.
    Returns [2, P]; pairs of a node with itself are dropped."""
    row, col = sort_edge_index(edge_index, num_nodes=num_nodes)
    rowptr = index2ptr(row, num_nodes)
    start = torch.arange(num_nodes).repeat(walks_per_node)
    walks = biased_random_walk(rowptr, col, start, walk_length)          # p = q = 1: uniform
    u = start.repeat_interleave(walk_length)
    v = walks[:, 1:].reshape(-1)
    keep = u != v
    return torch.stack([u[keep], v[keep]])


def _paper_unsup_loss(z_u: Tensor, z_v: Tensor, z_neg: Tensor) -> Tensor:
    """-log sigma(z_u . z_v) - mean over negatives of log sigma(-z_u . z_n) (Hamilton et al. 2017, eq. 1)."""
    pos = -F.logsigmoid((z_u * z_v).sum(-1)).mean()
    num_neg = z_neg.size(0) // z_u.size(0)
    neg = -F.logsigmoid(-(z_u.repeat_interleave(num_neg, 0) * z_neg).sum(-1)).mean()
    return pos + neg


def graphsage_unsup_rw_snapshots(data, seed: int, epochs: int = 99, eval_every: int = 3, sampled: bool = False,
                                 num_neg: int = 5, batch_size: int = 512,
                                 fanouts: tuple[int, int] = (25, 10)) -> dict[int, np.ndarray]:
    """Unsupervised GraphSAGE with the paper's loss: random-walk co-occurrence positives (fresh walks of length 5,
    one per node, every epoch) and negatives drawn with probability proportional to degree^0.75. Same encoder,
    optimiser, epochs and number of negatives as the thesis version, so only the loss differs.

    sampled=False: full-batch (one step per epoch). sampled=True: mini-batches of positive pairs, each node's
    computation graph sampled by NeighborLoader with the paper's fan-outs. Snapshots always use the full graph."""
    set_seed(seed)
    n = data.num_nodes
    enc = GraphSAGE(data.num_features, hidden_channels=64, num_layers=2, out_channels=32, dropout=0.5, aggr="mean")
    optimizer = torch.optim.Adam(enc.parameters(), lr=0.005)
    neg_dist = degree(data.edge_index[0], n).clamp(min=1) ** 0.75
    loader = NeighborLoader(data, num_neighbors=list(fanouts), batch_size=batch_size) if sampled else None
    snaps = {}
    for epoch in range(1, epochs + 1):
        enc.train()
        pairs = walk_pairs(data.edge_index, n)
        if not sampled:
            optimizer.zero_grad()
            z = enc(data.x, data.edge_index)
            neg = torch.multinomial(neg_dist, pairs.size(1) * num_neg, replacement=True)
            _paper_unsup_loss(z[pairs[0]], z[pairs[1]], z[neg]).backward()
            optimizer.step()
        else:
            for chunk in pairs[:, torch.randperm(pairs.size(1))].split(batch_size, dim=1):
                neg = torch.multinomial(neg_dist, chunk.size(1) * num_neg, replacement=True)
                nodes, inv = torch.cat([chunk[0], chunk[1], neg]).unique(return_inverse=True)
                sub = loader(nodes)                           # input nodes come first, in the given order
                z = enc(sub.x, sub.edge_index)[: nodes.numel()][inv]
                k = chunk.size(1)
                optimizer.zero_grad()
                _paper_unsup_loss(z[:k], z[k:2 * k], z[2 * k:]).backward()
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


# Supervised baselines (roadmap 3.1) at their papers' default settings; roadmap 3.2 tunes them (scripts/tune.py).
# Every model is trained by the same loop with the same epoch budget and early stopping on validation accuracy.
SUPERVISED = {  # name: (description, default hyperparameters)
    "graphsage_sup": ("GraphSAGE mean, 64 hidden, 2 layers, dropout 0.5 (thesis appendix)",
                      dict(hidden=64, layers=2, dropout=0.5, lr=0.005, weight_decay=5e-4)),
    "mlp": ("MLP on features only, 64 hidden, 2 layers, dropout 0.5",
            dict(hidden=64, layers=2, dropout=0.5, lr=0.01, weight_decay=5e-4)),
    "gcn": ("GCN, 16 hidden, 2 layers, dropout 0.5 (Kipf & Welling 2017)",
            dict(hidden=16, layers=2, dropout=0.5, lr=0.01, weight_decay=5e-4)),
    "gat": ("GAT, 8 heads x 8 hidden, 2 layers, dropout 0.6 (Velickovic et al. 2018)",
            dict(hidden=8, heads=8, layers=2, dropout=0.6, lr=0.005, weight_decay=5e-4)),
    "sgc": ("SGC, K = 2 propagation steps + linear layer (Wu et al. 2019)",
            dict(K=2, lr=0.2, weight_decay=5e-3)),
    "appnp": ("APPNP, MLP 64 hidden + K = 10, alpha = 0.1 (Gasteiger et al. 2019)",
              dict(hidden=64, layers=2, dropout=0.5, K=10, alpha=0.1, lr=0.01, weight_decay=5e-3)),
}
# Not architecture: how the input features are prepared. Same default (raw binary bag-of-words) for every model.
COMMON_DEFAULTS = dict(normalize_features=False)


def _dims(i, h, o, layers):
    return [i] + [h] * (layers - 1) + [o]


class _MLP(torch.nn.Module):
    def __init__(self, i, h, o, layers=2, dropout=0.5):
        super().__init__()
        d = _dims(i, h, o, layers)
        self.lins = torch.nn.ModuleList(torch.nn.Linear(a, b) for a, b in zip(d, d[1:]))
        self.dropout = dropout

    def forward(self, x, edge_index=None):
        for k, lin in enumerate(self.lins):
            x = lin(F.dropout(x, self.dropout, self.training))
            if k < len(self.lins) - 1:
                x = F.relu(x)
        return x


class _GCN(torch.nn.Module):
    def __init__(self, i, h, o, layers=2, dropout=0.5):
        super().__init__()
        d = _dims(i, h, o, layers)
        self.convs = torch.nn.ModuleList(GCNConv(a, b) for a, b in zip(d, d[1:]))
        self.dropout = dropout

    def forward(self, x, edge_index):
        for k, conv in enumerate(self.convs):
            x = conv(F.dropout(x, self.dropout, self.training), edge_index)
            if k < len(self.convs) - 1:
                x = F.relu(x)
        return x


class _GAT(torch.nn.Module):
    def __init__(self, i, h, o, layers=2, heads=8, dropout=0.6):
        super().__init__()
        self.convs = torch.nn.ModuleList()
        for k in range(layers):
            last = k == layers - 1
            self.convs.append(GATConv(i if k == 0 else h * heads, o if last else h, heads=1 if last else heads,
                                      concat=not last, dropout=dropout))
        self.dropout = dropout

    def forward(self, x, edge_index):
        for k, conv in enumerate(self.convs):
            x = conv(F.dropout(x, self.dropout, self.training), edge_index)
            if k < len(self.convs) - 1:
                x = F.elu(x)
        return x


class _SGC(torch.nn.Module):
    def __init__(self, i, o, K=2):
        super().__init__()
        self.conv = SGConv(i, o, K=K, cached=True)

    def forward(self, x, edge_index):
        return self.conv(x, edge_index)


class _APPNP(torch.nn.Module):
    def __init__(self, i, h, o, layers=2, K=10, alpha=0.1, dropout=0.5):
        super().__init__()
        self.mlp, self.prop = _MLP(i, h, o, layers, dropout), APPNP(K=K, alpha=alpha)

    def forward(self, x, edge_index):
        return self.prop(self.mlp(x), edge_index)


def hyperparameters(name: str, overrides: dict | None = None) -> dict:
    """Defaults for ``name`` (SUPERVISED + COMMON_DEFAULTS) with ``overrides`` applied; unknown keys are an error."""
    hp = {**SUPERVISED[name][1], **COMMON_DEFAULTS}
    unknown = set(overrides or {}) - set(hp)
    if unknown:
        raise ValueError(f"{name}: unknown hyperparameters {sorted(unknown)}")
    return {**hp, **(overrides or {})}


def build_supervised(name: str, num_features: int, num_classes: int, hp: dict | None = None) -> torch.nn.Module:
    hp = hyperparameters(name, hp)
    if name == "graphsage_sup":
        return GraphSAGE(num_features, hidden_channels=hp["hidden"], num_layers=hp["layers"], out_channels=num_classes,
                         dropout=hp["dropout"], aggr="mean")
    if name == "mlp":
        return _MLP(num_features, hp["hidden"], num_classes, hp["layers"], hp["dropout"])
    if name == "gcn":
        return _GCN(num_features, hp["hidden"], num_classes, hp["layers"], hp["dropout"])
    if name == "gat":
        return _GAT(num_features, hp["hidden"], num_classes, hp["layers"], hp["heads"], hp["dropout"])
    if name == "sgc":
        return _SGC(num_features, num_classes, hp["K"])
    if name == "appnp":
        return _APPNP(num_features, hp["hidden"], num_classes, hp["layers"], hp["K"], hp["alpha"], hp["dropout"])
    raise ValueError(f"unknown supervised model {name!r}; choose from {list(SUPERVISED)}")


def train_supervised(name: str, data, masks: dict[str, Tensor], seed: int, hp: dict | None = None,
                     max_epochs: int = 200, patience: int = 50) -> dict:
    """Full-batch training with early stopping on validation accuracy; the best-val weights are restored and
    test is scored once. The same loop and budget for every model in SUPERVISED; ``hp`` overrides the defaults."""
    hp = hyperparameters(name, hp)
    set_seed(seed)
    num_classes = int(data.y.max()) + 1
    model = build_supervised(name, data.num_features, num_classes, hp)
    optimizer = torch.optim.Adam(model.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"])
    x = data.x / data.x.sum(1, keepdim=True).clamp(min=1) if hp["normalize_features"] else data.x
    tr, va, te = masks["train"], masks["val"], masks["test"]
    best_val, best_state, best_epoch, waited = -1.0, None, 0, 0
    for epoch in range(1, max_epochs + 1):
        model.train()
        optimizer.zero_grad()
        F.cross_entropy(model(x, data.edge_index)[tr], data.y[tr]).backward()
        optimizer.step()
        model.eval()
        with torch.no_grad():
            val = (model(x, data.edge_index)[va].argmax(-1) == data.y[va]).float().mean().item()
        if val > best_val:
            best_val, best_state, best_epoch, waited = val, copy.deepcopy(model.state_dict()), epoch, 0
        else:
            waited += 1
            if waited >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        pred = model(x, data.edge_index).argmax(-1)
    return {"val_accuracy": best_val, "accuracy": (pred[te] == data.y[te]).float().mean().item(),
            "selected_epoch": best_epoch, "epochs_run": epoch}


def graphsage_supervised(data, masks: dict[str, Tensor], seed: int, max_epochs: int = 200,
                         patience: int = 50) -> dict:
    """Supervised GraphSAGE (thesis settings) = train_supervised("graphsage_sup", ...)."""
    return train_supervised("graphsage_sup", data, masks, seed, max_epochs=max_epochs, patience=patience)
