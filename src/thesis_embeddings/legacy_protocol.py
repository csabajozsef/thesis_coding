"""The thesis's original evaluation protocol, reproduced as functions (roadmap item 1.3).

Faithful to the 2025 notebooks on purpose, including their known weaknesses (docs: THESIS_MAP §8):
one seed (42), a random stratified 80/20 split, scikit-learn defaults, and the neighbour-label feature that
leaks test labels. Later roadmap items replace these pieces; this module exists so the old numbers can be
regenerated and compared. Sources:
  - tabular features and classifiers: legacy/experiment_one/tabular_models.ipynb
  - node2vec: legacy/experiment_one/n2v_embedding_classification.ipynb (+ thesis appendix: p = q = 1)
  - unsupervised GraphSAGE: legacy/experiment_one/graphsage_unsup_ham.ipynb (aggregator: mean, as in the thesis)
"""
from __future__ import annotations

import time

import networkx as nx
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from torch_geometric.nn import GraphSAGE, Node2Vec
from torch_geometric.utils import to_networkx

from thesis_embeddings.utils import set_seed

LEGACY_SEED = 42

# Thesis appendix hyperparameters.
NODE2VEC_PARAMS = dict(embedding_dim=128, walk_length=80, context_size=10, walks_per_node=10,
                       num_negative_samples=1, p=1.0, q=1.0, sparse=True)
NODE2VEC_EPOCHS = 40          # n2v_embedding_classification.ipynb
GRAPHSAGE_EPOCHS = 99         # graphsage_unsup_ham.ipynb loops `range(1, 100)`


def legacy_classifiers() -> dict:
    """The 7 classifiers exactly as in the notebooks (only RandomForest had an explicit random_state)."""
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "SVM": SVC(),
        "KNN": KNeighborsClassifier(),
        "Decision Tree": DecisionTreeClassifier(),
        "Random Forest": RandomForestClassifier(random_state=42),
        "Gradient Boosting": GradientBoostingClassifier(),
        "MLP": MLPClassifier(max_iter=500),
    }


def legacy_split_masks(y) -> tuple[torch.Tensor, torch.Tensor]:
    """The thesis's 80/20 stratified split (random_state=42) as boolean train/test masks over all nodes.

    ``train_test_split`` shuffles by ``y`` and ``random_state`` only, so this is the same partition that
    ``evaluate_legacy`` uses for any feature matrix.
    """
    y = np.asarray(y)
    idx_train, idx_test = train_test_split(np.arange(len(y)), test_size=0.2, random_state=42, stratify=y)
    train = torch.zeros(len(y), dtype=torch.bool)
    train[idx_train] = True
    return train, ~train


def evaluate_legacy(X, y, seed: int = LEGACY_SEED) -> list[dict]:
    """80/20 stratified split (random_state=42), fit each classifier, score once on the 20 %.

    Returns one dict per classifier with accuracy, balanced accuracy and fit+predict time. The global seed is reset
    first so classifiers without a random_state are deterministic (the notebooks relied on the global NumPy seed).
    """
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    set_seed(seed)
    out = []
    for name, clf in legacy_classifiers().items():
        t0 = time.perf_counter()
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)
        out.append({
            "classifier": name,
            "accuracy": accuracy_score(y_test, y_pred),
            "balanced_accuracy": balanced_accuracy_score(y_test, y_pred),
            "runtime_s": time.perf_counter() - t0,
        })
    return out


def tabular_features(data) -> pd.DataFrame:
    """Bag-of-words columns ``feat_*`` plus the hand-built ``*_m`` columns from tabular_models.ipynb.

    ``neighbor_labels_avg_m`` is the thesis's leaky feature: the mean *class id* of all neighbours, using the true
    labels of every node, test nodes included. Reproduced only for comparison; roadmap 1.4 replaces it.
    """
    x = data.x.cpu().numpy()
    df = pd.DataFrame(x, columns=[f"feat_{i}" for i in range(x.shape[1])])
    labels = pd.Series(data.y.cpu().numpy())
    G = to_networkx(data, to_undirected=True)
    df["clustering_coef_m"] = pd.Series(nx.clustering(G))
    df["degree_centrality_m"] = pd.Series(nx.degree_centrality(G))
    df["eigen_centrality_m"] = pd.Series(nx.eigenvector_centrality(G, max_iter=1000))
    df["degree_m"] = pd.Series(dict(G.degree()))
    # Off by default in the notebook's add_new_features(), but the thesis's "structural only" column is matched far
    # better with them (see results/legacy_vs_thesis.md), so both variants are computed.
    df["betweenness_centrality_m"] = pd.Series(nx.betweenness_centrality(G, normalized=True))
    df["closeness_centrality_m"] = pd.Series(nx.closeness_centrality(G))
    df["neighbor_labels_avg_m"] = pd.Series({
        n: labels.loc[list(G.neighbors(n))].values.mean() if G.degree(n) else float("nan") for n in G.nodes()
    })
    return df


STRUCTURAL = ["clustering_coef_m", "degree_centrality_m", "eigen_centrality_m", "degree_m"]
STRUCTURAL_6 = STRUCTURAL + ["betweenness_centrality_m", "closeness_centrality_m"]
_BOW = lambda df: [c for c in df.columns if c.startswith("feat_")]

# Thesis Table 2.1 columns -> feature selection on tabular_features().
TABULAR_COLUMNS = {
    "bow": lambda df: df.filter(like="feat_"),
    "bow_structural": lambda df: df[[c for c in df.columns if c.startswith("feat_")] + STRUCTURAL],
    "structural": lambda df: df[STRUCTURAL],
    "bow_neighbor_labels_LEAKY": lambda df: df[_BOW(df) + ["neighbor_labels_avg_m"]],
    # Variants with the two extra centralities (hypothesis: what the thesis table actually used).
    "structural_6": lambda df: df[STRUCTURAL_6],
    "bow_structural_6": lambda df: df[_BOW(df) + STRUCTURAL_6],
}
# Which thesis Table 2.1 column each variant should be compared with.
THESIS_COLUMN = {"structural_6": "structural", "bow_structural_6": "bow_structural"}


def node2vec_embeddings(data, epochs: int = NODE2VEC_EPOCHS, seed: int = LEGACY_SEED) -> np.ndarray:
    """Train PyG Node2Vec (thesis appendix parameters) and return the embedding table after the last epoch.

    As in the notebook, the final-epoch embeddings are used (the notebook saved a "best test epoch" checkpoint but
    never loaded it back).
    """
    set_seed(seed)
    model = Node2Vec(data.edge_index, **NODE2VEC_PARAMS)
    loader = model.loader(batch_size=128, shuffle=True, num_workers=0)
    optimizer = torch.optim.SparseAdam(list(model.parameters()), lr=0.01)
    for _ in range(epochs):
        model.train()
        for pos_rw, neg_rw in loader:
            optimizer.zero_grad()
            loss = model.loss(pos_rw, neg_rw)
            loss.backward()
            optimizer.step()
    model.eval()
    with torch.no_grad():
        return model.embedding.weight.cpu().numpy()


def _unsup_loss(embeddings, pos_edge_index, num_neg: int = 5):
    """The notebook's skip-gram-style loss: 1-hop edges as positives, uniform random negatives."""
    i, j = pos_edge_index
    z_i, z_j = embeddings[i], embeddings[j]
    pos_loss = -torch.log(torch.sigmoid((z_i * z_j).sum(dim=-1)) + 1e-15).mean()
    neg_j = torch.randint(0, embeddings.size(0), (i.size(0) * num_neg,))
    z_i_rep = z_i.repeat_interleave(num_neg, dim=0)
    neg_loss = -torch.log(torch.sigmoid(-(z_i_rep * embeddings[neg_j]).sum(dim=-1)) + 1e-15).mean()
    return pos_loss + neg_loss


def graphsage_unsup_embeddings(data, epochs: int = GRAPHSAGE_EPOCHS, seed: int = LEGACY_SEED) -> np.ndarray:
    """Full-batch unsupervised GraphSAGE (mean aggregator, 64 hidden, 2 layers, 32 out, dropout 0.5, lr 0.005)."""
    set_seed(seed)
    encoder = GraphSAGE(in_channels=data.num_features, hidden_channels=64, num_layers=2,
                        aggr="mean", out_channels=32, dropout=0.5)
    optimizer = torch.optim.Adam(encoder.parameters(), lr=0.005)
    encoder.train()
    for _ in range(epochs):
        optimizer.zero_grad()
        loss = _unsup_loss(encoder(data.x, data.edge_index), data.edge_index)
        loss.backward()
        optimizer.step()
    encoder.eval()
    with torch.no_grad():
        return encoder(data.x, data.edge_index).cpu().numpy()
