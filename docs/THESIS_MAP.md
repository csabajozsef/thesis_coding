# Thesis map — *Graph embeddings and their applications*

> A guide to what this repository contains, what each file does, what results it produced, and what state it is in.
> Written in December 2026 as the starting point for the "thesis revisited" upgrade. The original thesis version is
> tagged `v1.0-thesis` (with a GitHub Release holding the PDFs).

---

## 1. TL;DR

A Mathematics BSc thesis (ELTE, 2025, written in Hungarian) that explains how **node embeddings** work — turning each
node of a graph into a vector — and tests two classic methods:

- **node2vec** (2016): a *shallow* method. Random walks over the graph + the word2vec skip-gram model. Uses only the
  graph structure.
- **GraphSAGE** (2017): a *deep* method (a graph neural network). Each node's vector is built by aggregating its
  neighbours' features. Uses structure **and** node features, and can embed unseen nodes (inductive).

Two experiments:

1. **Node classification on Cora** (2,708 papers, 7 topics). Classic ML on hand-built features vs. ML on node2vec and
   GraphSAGE embeddings. **GraphSAGE embeddings came out best (≈0.85–0.88 accuracy)**, node2vec (≈0.80–0.84) beat
   the hand-built structural features by far, and the bag-of-words baseline sat at ≈0.75–0.77.
2. **Runtime scaling on synthetic Erdős–Rényi graphs** (10 → 10,000 nodes). node2vec time grew roughly linearly with
   the number of nodes; GraphSAGE was much faster in absolute terms.

The code is Jupyter notebooks on top of PyTorch Geometric plus five helper modules in `src/`. It is a faithful record
of the thesis work, but in its current form it does **not run out of the box** (see §8).

---

## 2. The thesis document

| | |
|---|---|
| Title | *Gráfbeágyazások és alkalmazásaik* (Graph embeddings and their applications) |
| Author | Csaba József (Hungarian order: József Csaba) |
| Supervisor | Dr. Lukács András, Department of Computer Science, ELTE Faculty of Science |
| Degree | Mathematics BSc, analyst specialisation, 2025 |
| Length | 36 pages, Hungarian, 21 references |
| Files | `Full thesis - Gráfbeágyazások és alkalmazásaik.pdf`, `Thesis summary (English).pdf` (1 page, AI-written) |
| Stated method | "Watch one, try one, teach one" — written as the introduction the author wished he had had, in Hungarian |

### Chapter structure (English)

**1. Embedding algorithms** (theory, pp. 2–21)
- 1.1 From graphs to embeddings — graph storage (edge list, adjacency list/matrix), why graphs are non-Euclidean data.
- 1.2 The node2vec algorithm — random walks, skip-gram, negative sampling; the **p** (return) and **q** (in-out)
  parameters that bias walks towards BFS-like (local) or DFS-like (exploratory) behaviour.
- 1.3 Drawbacks of shallow embeddings — not inductive, parameters grow with |V|, cannot use node features.
- 1.4 Graph neural networks — message passing; 1.4.1 GCN; 1.4.2 weighting neighbours (attention / GAT).
- 1.5 GraphSAGE — sampling + aggregating neighbours; 1.5.1 unsupervised random-walk-based loss; 1.5.2 three
  aggregators (mean, pooling, LSTM).
- 1.6 The encoder–decoder framework (Hamilton et al.) as a unifying view.
- 1.7 Expressive power of models — universal approximation, GIN / Weisfeiler–Lehman view ("How powerful are GNNs?").

**2. Graphs in practice** (experiments, pp. 22–29)
- 2.1 Setup, 2.2 coding setup (Python 3.10, PyTorch Geometric 2.6.1, CUDA on an RTX 3060).
- 2.3 Describing graphs — degree, clustering coefficient, graphlets, centralities (degree, eigenvector,
  betweenness, closeness), degree distribution.
- 2.4.1 Case study: Cora node classification (Experiment 1).
- 2.4.2 The Erdős–Rényi model — G(n,p) vs G(n,m), expected clustering ≈ k/n, average path length formula.
- 2.4.3 Runtime of the algorithms (Experiment 2).

**3. Summary and future work** (p. 30) — see §7.

**Appendix** — hyperparameters used on Cora (copied in §5.3) and "all seeds fixed at 42".

---

## 3. Repository layout

```
thesis_coding/
├── README.md                                      short description, links to the PDFs
├── requirements.txt                               152 pinned packages (pip freeze from Windows, UTF-16 encoded)
├── .gitignore                                     venvs, data/, training_data/, plots/, er_graphs/ …
├── Full thesis - Gráfbeágyazások és alkalmazásaik.pdf   (2.7 MB)
├── Thesis summary (English).pdf
│
├── CORA_dataset_exploration.ipynb                 ┐ "demo" copies chosen for the repo front page
├── node2vec_node_embedding_classification.ipynb   │ (near-identical to their experiment_one twins,
├── GraphSAGE_node_embedding_classification.ipynb  ┘  only imports/paths differ)
│
├── src/                                           helper modules (see §4)
│   ├── utils.py  graph_creation.py  graph_vis.py  training.py  train_n2v.py
│   └── __pycache__/                               ← committed by mistake
│
├── experiment_one/                                Experiment 1 — Cora node classification (§5)
│   ├── dataset_manual_feaure_extract.ipynb        dataset stats, plots, hand-built features
│   ├── tabular_models.ipynb                       classic ML on bag-of-words + structural features
│   ├── n2v_embedding_classification.ipynb         node2vec embeddings → 7 classifiers
│   ├── cora_n2v p_q_comparisons.ipynb             p=1,q=2 vs p=2,q=1 on Cora
│   ├── GraphSAGE_sup.ipynb                        supervised GraphSAGE → embeddings → 7 classifiers
│   ├── graphsage_unsup_ham.ipynb                  unsupervised GraphSAGE (custom skip-gram loss)
│   ├── gcn.ipynb                                  2-layer GCN → embeddings → 7 classifiers
│   └── GS_embedding_classifiaction.ipynb          empty stub (imports only)
│
├── experiment_two/                                Experiment 2 — runtime scaling (§6)
│   ├── timing_n2v_embedding_classification.ipynb
│   ├── timing_gs_embedding_classification.ipynb
│   ├── time_pecanpy.ipynb                         started comparison with PecanPy (fast node2vec)
│   └── graph_0..3.edg                             ER edge lists (10, 100, 500, 1000 nodes) for PecanPy
│
└── unfinished_experiments/                        side quests that did not make it into the thesis (§7)
    ├── bfs_dfs_graph creation.ipynb               the biggest one: graphs that favour BFS vs DFS walks
    ├── n2v p_q_comparisons.ipynb                  p/q tests on synthetic community/hierarchy graphs
    ├── n2v_vs_GS_embeddigns.ipynb                 model-saving/loading and comparison scaffolding
    ├── GraphSAGE_tutorial_file.ipynb              PyG link-prediction tutorial adaptation
    ├── GraphSage_unsup.ipynb                      LinkNeighborLoader-based unsupervised GraphSAGE
    ├── graphsage_sup_ham.ipynb                    early supervised GraphSAGE attempt
    └── dataset_intros.ipynb                       Cora/Citeseer/PubMed stats, ER graphs with fixed avg degree
```

Git history: 22 commits, 28 Dec 2024 → 17 Jul 2025. The last commit ("Added src files") moved the helper modules from
the repo root into `src/`, which is what broke the notebook imports (§8).

---

## 4. Shared code — `src/`

| Module | Lines | What it does | State |
|---|---|---|---|
| `utils.py` | 196 | `set_seeds_and_device()` (seed 42, picks CUDA if present); networkx → PyG conversion; `create_masks()` (random 70/30 train/test masks); `file_name_generator()` (encodes params + accuracy into model file names); community labelling with greedy modularity or Louvain. | Works; `get_best_acc_from_models()` is an empty stub. |
| `graph_creation.py` | 152 | Synthetic graph generators: stochastic block model with community labels; balanced tree with depth labels ("hierarchy"); a newer hierarchical generator with noise edges. | Works; used mainly by the unfinished BFS/DFS work. |
| `graph_vis.py` | 314 | `print_graph_info_basic/cluster()` (nodes, edges, degree, components, clustering, transitivity…), PyG data visualiser (class histogram), networkx drawing helper. | Works; prints are verbose. |
| `training.py` | 403 | `load_dataset()` (Planetoid: Cora/Citeseer/PubMed); node2vec init/train/test helpers; `model_training_n2v()` — trains for N epochs, evaluates every epoch, saves the best model + params JSON, plots accuracy; `create_parameters_dict()` — p/q grid. | Imports `modules.utils`, a package that no longer exists. `node2vec_hyper_paramter_tuning()` is an empty stub (Optuna idea). |
| `train_n2v.py` | 83 | Loops `model_training_n2v` over datasets × p/q grid. Two near-duplicate functions (`train_node2vecs`, `train_node2vec`) differing only in save path. | Same broken `modules.` imports; sets seeds/device and builds the p/q grid at import time. |

The GraphSAGE and GCN code is **not** in `src/`; it lives inline in the notebooks, as does the
"embeddings → 7 scikit-learn classifiers" evaluation loop (copy-pasted into ~6 notebooks).

---

## 5. Experiment 1 — node classification on Cora

### 5.1 Question
Do learned embeddings beat what a data scientist can build by hand from a graph, when both are fed to the same
off-the-shelf classifiers?

### 5.2 Dataset
Cora citation network via PyTorch Geometric `Planetoid`: 2,708 papers, 5,278 undirected edges (the thesis quotes the
raw 5,429), average degree ≈ 7.8, 1,433-word binary bag-of-words per paper, 7 topic classes. Class sizes:
351 / 217 / 418 / **818** / 426 / 298 / 180 — class 3 dominates, which the thesis notes as the reason for its high
per-class accuracy. Degree distribution looks power-law (plotted linear and log–log, coloured by average class colour).

### 5.3 Pipeline

```
                    ┌─ bag-of-words (1433) ─────────────────────────────┐
Cora ── features ───┼─ + structural metrics (degree, clustering, eigen) ┤
                    ├─ structural metrics only ─────────────────────────┤
                    ├─ + neighbours' average label ─────────────────────┤──► 80/20 stratified split ──► 7 sklearn
                    ├─ node2vec embedding (128-d) ──────────────────────┤     (random_state=42)          classifiers
                    └─ GraphSAGE embedding (32-d) ──────────────────────┘                                (default params)
```

Classifiers: Logistic Regression, SVM, KNN, Decision Tree, Random Forest, Gradient Boosting, MLP — all scikit-learn
defaults, deliberately no tuning ("we compare models to each other, not chase the best score").

Hyperparameters (thesis appendix):

| node2vec | | GraphSAGE | |
|---|---|---|---|
| embedding dim | 128 | learning rate | 0.005 |
| walk length | 80 | hidden dim | 64 |
| context size | 10 | layers | 2 |
| walks per node | 10 | aggregator | mean |
| negative samples | 1 | batch size | 128 |
| p, q | 1, 1 | epochs | 100 |
| | | dropout | 0.5 |
| | | output dim | 32 |

### 5.4 Results (thesis Table 2.1 — accuracy on the 20% test split)

| Classifier | Bag-of-words baseline | BoW + structural | Structural only | BoW + neighbours' labels | node2vec | GraphSAGE |
|---|---|---|---|---|---|---|
| Logistic regression | 0.7657 | 0.7638 | 0.3229 | 0.8100 | 0.7970 | **0.8782** |
| SVM | 0.7528 | 0.6845 | 0.3026 | 0.8339 | 0.8265 | **0.8708** |
| Decision tree | 0.6458 | 0.6347 | 0.4686 | 0.7546 | 0.6365 | **0.7656** |
| Random forest | 0.7657 | 0.7638 | 0.5185 | 0.8321 | 0.8394 | **0.8782** |
| Gradient boosting | 0.7362 | 0.7399 | 0.5258 | 0.8247 | 0.8321 | **0.8579** |
| MLP | 0.7638 | 0.7675 | 0.3985 | 0.8118 | 0.8118 | **0.8487** |

Which notebook makes which column:

| Column | Notebook |
|---|---|
| Baseline, BoW + structural, structural only, BoW + neighbours' labels | `experiment_one/tabular_models.ipynb` (columns toggled by editing which features are kept — only the last configuration's output is saved) |
| node2vec | `experiment_one/n2v_embedding_classification.ipynb` (= top-level `node2vec_node_embedding_classification.ipynb`) |
| GraphSAGE | `experiment_one/graphsage_unsup_ham.ipynb` (thesis reports the unsupervised mean-aggregator model) |
| — (not in table) | `GraphSAGE_sup.ipynb`, `gcn.ipynb` |

What the saved notebook outputs show (useful for checking reproducibility):

| Notebook | Saved result |
|---|---|
| node2vec, 40 epochs, p=1 q=2 | internal LR accuracy on PyG's public split rises to ≈0.71; downstream 80/20: RF 0.838, SVM 0.834, GB 0.823, MLP 0.814, KNN 0.812, LR 0.795, DT 0.592 (close to, not identical with, the thesis column) |
| GraphSAGE supervised (mean) | test acc on public split ≈0.77 after 100 epochs; downstream: GB 0.845, LR 0.836, RF 0.836, KNN 0.819, MLP 0.817, SVM 0.810, DT 0.755 |
| GCN (2-layer, 16 hidden) | test acc on public split ≈0.80; downstream: MLP 0.845, RF/GB 0.841, LR 0.836, SVM 0.834, KNN 0.827, DT 0.799 |
| GraphSAGE unsupervised | last run used the **LSTM** aggregator and crashed (tried to allocate ≈50 GB RAM); the classifier cell below ran on stale embeddings (≈0.42). The thesis GraphSAGE column is therefore **not visible in any saved output**. |
| Tabular, neighbours' label feature alone | LR 0.605 … GB/MLP 0.764 |
| p/q on Cora, 12 epochs | p=1,q=2 → 0.565; p=2,q=1 → 0.614 (not converged; thesis concludes no measurable difference on Cora) |

### 5.5 Thesis conclusions
- Bag-of-words alone is already a strong baseline (≈0.75–0.77).
- Adding simple structural metrics does **not** help (slightly hurts); on their own they are weak (0.30–0.53).
- Neighbour information helps a lot (≈0.81–0.83).
- node2vec, using **only** structure, reaches ≈0.80–0.84 — far better than hand-built structural metrics, and
  sometimes better than the best tabular model.
- GraphSAGE is best overall, because it combines the random-walk objective with aggregated neighbour features.
- Mean aggregator beat max; LSTM aggregator would not fit in desktop memory; supervised ≈ unsupervised.
- No hyperparameter tuning was done, so this is not the ceiling for Cora.

---

## 6. Experiment 2 — runtime scaling on Erdős–Rényi graphs

### 6.1 Setup
- Graphs: `nx.erdos_renyi_graph(n, p=0.1)` for n ∈ {10, 100, 500, 1000, 5000, 10000}; labels from Louvain
  communities; random 70/30 masks. Cached as `.gpickle` / `.pt` (git-ignored, not in repo).
- node2vec: same parameters as Experiment 1 (q=2), **1 epoch**, timed end-to-end.
- GraphSAGE: supervised, mean aggregator, random 32-d node features (ER graphs have none), **10 full-batch epochs**.
- Thesis states times are the average of 5 runs and plots them log–log (Figure 2.4).

### 6.2 Saved timings (single run, CPU)

| Nodes | Edges (directed pairs) | node2vec, 1 epoch | GraphSAGE, 10 epochs |
|---|---|---|---|
| 10 | 18 | 1.3 s | — |
| 100 | 940 | 6.5 s | — |
| 500 | 25,150 | — | 0.21 s |
| 1,000 | 100,098 | 52.1 s | 0.35 s |
| 5,000 | 2,502,890 | — | 13.0 s |
| 10,000 | 9,991,262 | 595.1 s | 70.8 s |

### 6.3 Thesis conclusion
node2vec scales as O(|V|), consistent with the original paper. GraphSAGE should be O(|V|·S^K) with constant sample
size S and depth K, so also near-linear; the observed behaviour "matched". An irregularity around 10³ nodes is
attributed to implementation details or the graph generator.

### 6.4 PecanPy
`time_pecanpy.ipynb` exports the ER graphs as `.edg` files and runs PecanPy's `SparseOTF` walks + gensim Word2Vec on
the 1,000-node graph, but the timing comparison was never finished. (The thesis future-work section mentions "more
efficient implementations I have found" — this is it.)

---

## 7. Unfinished experiments and stated future work

### 7.1 What the side notebooks were exploring
- **BFS vs DFS graphs (`bfs_dfs_graph creation.ipynb`, 54 cells)** — the most ambitious idea. Plan written in the
  notebook: generate one graph family where *local/community* structure matters (stochastic block model → favours
  BFS-like walks, high q) and one where *hierarchical/role* structure matters (trees with depth labels → favours
  DFS-like, exploratory walks; the notebooks set p=200, q=1 for this); train a BFS-heavy and a DFS-heavy node2vec on each; score them in a **2×2 matrix**.
  Open question noted: "which graph property makes BFS or DFS preferable?". Got as far as generators, labelling and a
  few node2vec runs (accuracies 0.15–0.24 on synthetic hierarchies), no conclusion.
- **p/q on synthetic graphs (`n2v p_q_comparisons.ipynb`)** — same idea on small SBM and hierarchy graphs; 12 plots.
- **Model bookkeeping (`n2v_vs_GS_embeddigns.ipynb`)** — how to find the best saved model; the temporary fix was
  "put the accuracy in the file name".
- **GraphSAGE variants** — PyG `LinkNeighborLoader` link-prediction style unsupervised training (the "proper"
  mini-batch way), an early supervised attempt.
- **Dataset intros** — Cora/Citeseer/PubMed statistics; ER graphs generated with a *fixed average degree* (a better
  design for scaling tests than fixed p — see §8.2).

### 7.2 Future work listed in the thesis (Chapter 3)
1. Hyperparameter optimisation (not done in the thesis).
2. Link graph metrics ↔ model parameters ↔ performance, to map each algorithm's strengths and weaknesses — and in
   principle construct the best/worst datasets for a given model.
3. Graphs whose nodes carry **time series** (sensor networks) — of personal interest to the author.
4. An efficient LSTM aggregator for GraphSAGE.
5. Using node2vec embeddings as input features for other algorithms.
6. Compare with the more efficient implementations found (PecanPy).
7. Whole-graph classification and its relationship to node embeddings.
8. Newer models published in the last few years.

---

## 8. Current state: reproducibility and code health

Plain findings, so the upgrade work starts from facts. None of this changes what the thesis argued; it is about making
the code runnable and the numbers trustworthy today.

### 8.1 It does not run as-is
- **Broken imports.** Notebooks do `sys.path.append('../')` or `'./modules'` then `import training`; some use
  `import modules.utils`. `src/training.py` and `src/train_n2v.py` import `modules.utils`. After the last commit moved
  the files to `src/`, none of these paths exist.
- **requirements.txt** is a Windows `pip freeze` saved as UTF-16 (pip on Linux/macOS chokes on it), includes
  Windows-only packages (`pywin32`, `pywinpty`), lots of Jupyter plumbing, and misses packages the notebooks use
  (`seaborn`, `pecanpy`, `gensim`). The README says Python 3.10.4; the `.gitignore` also mentions a 3.13 venv.
- **Hard-coded Windows paths** for saving figures (`C:\Users\csaba\...\plots\...`).
- **Data and models are git-ignored** (`training_data/`, `er_graphs/`, `er_data/`), so notebooks expect folders that
  a fresh clone lacks (Planetoid will re-download Cora; ER graphs are regenerated without a seed → different graphs).
- `src/__pycache__/` is committed.
- README says "runs on CPU, CUDA version yet to be added"; the thesis says training ran on CUDA (RTX 3060).

### 8.2 Things worth revisiting in the method (improvement opportunities)
- **Neighbour-label feature leaks test labels.** `neighbor_labels_avg_m` averages the *true* labels of all
  neighbours, including nodes that end up in the test split, and averages class IDs as if they were numbers. The
  0.81–0.83 column is therefore optimistic. A clean version uses only training-node labels (or label propagation) and
  one-hot / count encoding.
- **Model selection on the test set.** `model_training_n2v` keeps the epoch with the best *test* accuracy; a
  validation split should pick the epoch.
- **Two evaluation protocols are mixed.** GNNs are trained on PyG's public split (140 train / 500 val / 1000 test),
  then their embeddings are re-evaluated on a random 80/20 split — some of the 140 labelled training nodes land in that
  test set. node2vec is unsupervised, so it doesn't have this issue.
- **Single runs, one seed.** No error bars; the saved outputs differ from the thesis table by up to a few points.
  Multiple seeds + mean ± std would make the comparison robust.
- **Unsupervised GraphSAGE loss** uses direct edges as positive pairs (1-hop), not random-walk co-occurrence as in
  the paper (the thesis text describes the latter). `NeighborSampler` is created but unused — training is full-batch.
- **Erdős–Rényi with fixed p = 0.1 makes graphs denser as they grow** (average degree ≈ 0.1·n: 1 at n=10, ~1,000 at
  n=10,000). Node count and edge count are therefore confounded. node2vec's cost depends mostly on walks per node, so it
  still looks linear in |V| (×11.4 from 1k→10k nodes). Full-batch GraphSAGE's cost follows |E|: from 5k→10k nodes, edges
  ×4.0 and time ×5.4, and from 1k→10k nodes time ×200 — super-linear in |V|. A fixed average degree (as in
  `dataset_intros.ipynb`) or neighbour sampling would test the O(|V|·S^K) claim properly.
- **Louvain labels on ER graphs** are essentially arbitrary (ER graphs have no real community structure), so the
  accuracies printed during timing runs carry no meaning — fine, because Experiment 2 is only about time.
- Supervised GraphSAGE uses `out_channels=32` with cross-entropy over 7 classes (25 logits never used); harmless but
  worth cleaning up.
- node2vec on Cora took ~70–185 s per epoch on CPU — very slow for a graph this size, likely `num_workers=0` walk
  sampling; PecanPy or GPU would cut this dramatically.

### 8.3 Code structure
- The "train 7 classifiers on X" block is copy-pasted in ~6 notebooks; GraphSAGE/GCN models are defined inline.
- Notebook outputs are the only record of results (no results files, no tables generated by code).
- Two duplicate notebook sets (top-level demos vs `experiment_one/`).
- Filename typos (`feaure`, `classifiaction`, `embeddigns`) and spaces in names make CLI use awkward.

---

## 9. Key numbers cheat sheet

- Cora: 2,708 nodes · 5,278 edges · 1,433 features · 7 classes · avg degree ≈ 7.8
- Best result in the thesis: **0.8782** (GraphSAGE embedding + logistic regression or random forest)
- Best node2vec result: **0.8394** (random forest)
- Bag-of-words baseline best: **0.7657**
- Structural features only, best: **0.5258**
- node2vec 1 epoch on 10k-node ER graph (CPU): **≈595 s**; GraphSAGE 10 epochs: **≈71 s**
- Seeds: 42 everywhere · Python 3.10 · PyTorch 2.5.1 · PyG 2.6.1 · scikit-learn 1.6.0

---

## 10. Mini-glossary

- **Node embedding** — a vector per node so that similar nodes get nearby vectors.
- **Shallow vs deep embedding** — shallow: a lookup table with one learned vector per node (node2vec). Deep: a neural
  network computes the vector from features and neighbours (GraphSAGE, GCN).
- **Transductive vs inductive** — transductive methods only embed nodes seen in training; inductive ones can embed new
  nodes or new graphs.
- **p / q (node2vec)** — low q pushes walks outward (DFS-like, captures roles/hierarchy); high q keeps them local
  (BFS-like, captures communities). p controls how likely a walk returns to where it came from.
- **Aggregator (GraphSAGE)** — how neighbour vectors are combined: mean, max-pooling, or an LSTM.
- **Cora / Planetoid** — standard small citation benchmarks (Cora, CiteSeer, PubMed) bundled in PyTorch Geometric.
- **Erdős–Rényi G(n, p)** — random graph where every pair of nodes is connected with probability p.
