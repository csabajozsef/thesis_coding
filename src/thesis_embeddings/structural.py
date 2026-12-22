"""Role-aware node features for the BFS vs DFS experiment (roadmap 3.6): hand-made structural features and
GraphWave (Donnat et al., KDD 2018). Neither uses labels."""
from __future__ import annotations

import networkx as nx
import numpy as np
from torch_geometric.data import Data
from torch_geometric.utils import to_networkx


def structural_features(data: Data) -> np.ndarray:
    """Per node: degree, clustering, triangles, core number, mean/max neighbour degree, number of 2-hop nodes."""
    g = to_networkx(data, to_undirected=True)
    deg = dict(g.degree())
    clus, tri, core = nx.clustering(g), nx.triangles(g), nx.core_number(g)
    rows = []
    for v in range(data.num_nodes):
        nb = [deg[u] for u in g[v]] or [0]
        two_hop = len(nx.single_source_shortest_path_length(g, v, cutoff=2)) - 1 - deg[v]
        rows.append([deg[v], clus[v], tri[v], core[v], np.mean(nb), np.max(nb), two_hop])
    return np.asarray(rows, dtype=float)


def graphwave(data: Data, n_t: int = 50, t_max: float = 100.0, eta: float = 0.85, gamma: float = 0.95) -> np.ndarray:
    """GraphWave embeddings: for each node, the empirical characteristic function of its heat-wavelet coefficients,
    sampled at ``n_t`` points in [0, t_max], real and imaginary parts, at two scales (the paper's automatic s_min and
    s_max, from the smallest non-zero and the largest Laplacian eigenvalue). Exact eigendecomposition: fine for
    graphs of a few thousand nodes. Returns [n, 4 * n_t]."""
    g = to_networkx(data, to_undirected=True)
    L = nx.laplacian_matrix(g, nodelist=range(data.num_nodes)).toarray().astype(float)
    lam, U = np.linalg.eigh(L)
    nonzero = lam[lam > 1e-8]
    geo = np.sqrt(nonzero.min() * lam.max())
    scales = [-np.log(eta) / geo, -np.log(gamma) / geo]
    ts = np.linspace(0, t_max, n_t)
    feats = []
    for s in scales:
        psi = (U * np.exp(-s * lam)) @ U.T                 # column a = wavelet centred on node a
        phase = np.exp(1j * psi[:, :, None] * ts[None, None, :]).mean(axis=0)   # [n, n_t]
        feats += [phase.real, phase.imag]
    return np.concatenate(feats, axis=1)
