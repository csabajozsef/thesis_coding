# Shallow vs deep node embeddings, revisited: report

*Roadmap item 4.3, December 2026.*
Every number here comes from a file in `results/` produced by a committed script, or (marked "thesis") from the
2025 thesis itself. Code: <https://github.com/csabajozsef/thesis_coding>; interactive results:
<https://csabajozsef.github.io/thesis_coding/>.

---

## 1. Summary

The 2025 BSc thesis (*Gráfbeágyazások és alkalmazásaik*, ELTE) compared node2vec and GraphSAGE on Cora node
classification and timed both on Erdős–Rényi graphs. This upgrade first reproduced the thesis numbers in a modern
environment, then re-ran everything under a fair protocol (fixed splits, 10 seeds, choices on validation only, no
label leakage), added the baselines a 2026 reader expects, and answered the thesis's open questions.

- **The thesis's headline ranking holds:** unsupervised GraphSAGE embeddings beat node2vec, which beats
  bag-of-words, on both split schemes.
- **But GraphSAGE is not the best model.** Classic GNNs (APPNP, SGC, GAT, GCN), with their paper defaults, are
  stronger; with few labels they beat supervised GraphSAGE by more than one standard deviation.
- **One thesis feature was invalid.** The "neighbours' labels" feature used test labels. Rebuilt from training
  labels only, it is valid and actually scores higher.
- **The thesis's BFS vs DFS question has an answer:** what matters is whether labels follow proximity
  (communities) or position (roles), not q. node2vec handles community labels at every q and fails on role labels
  at every q.
- **The runtime study was confounded** (fixed p = 0.1 made edges grow like n²). Redone one factor at a time: both
  methods are linear in |V| at fixed average degree.

## 2. What changed in the method

| Thesis | Now |
|---|---|
| One random 80/20 split, seed 42 | Planetoid public split (140 labels) **and** random stratified 60/20/20; one `make_splits` function for every method |
| One run | 10 seeds (5 for the synthetic property map); mean ± std |
| Epochs and settings picked by looking at results | Epochs, early stopping and hyperparameters chosen on **validation** only; test scored once |
| Neighbour-label feature from all neighbours' true labels | Training neighbours only; `tests/test_no_label_leak.py` guards it |
| ER graphs with p = 0.1 | Fixed average degree, fixed n, and the thesis design side by side; phases timed separately; median of 5 after a warm-up; one thread |
| Notebooks | Scripts write CSVs to `results/`; notebooks and the site only read them; README tables are generated and tested |

## 3. Reproducing the thesis first

Before changing anything, the thesis protocol (seed 42, random 80/20, scikit-learn defaults) was re-run in the new
environment (Python 3.12, PyTorch 2.12, PyG 2.8; `results/legacy_vs_thesis.md`):

- Bag-of-words: reproduced **exactly** (6/6 classifiers to four decimals).
- Leaky neighbour-label feature: 5/6 exact.
- node2vec (logistic regression): thesis 0.7970, re-run 0.7989.
- Unsupervised GraphSAGE (logistic regression): thesis 0.8782, re-run 0.8524. The thesis's GraphSAGE column was
  not visible in any saved notebook output (the last saved run used an LSTM aggregator and crashed), so this is the
  closest reconstruction.

## 4. Cora under the fair protocol

Test accuracy, logistic regression for embeddings, mean ± std over 10 seeds (`results/cora_summary.csv`):

| Method | Public split (140 labels) | Random 60/20/20 |
|---|---|---|
| Bag-of-words features | 0.576 ± 0.000 | 0.751 ± 0.011 |
| node2vec embeddings | 0.713 ± 0.009 | 0.807 ± 0.017 |
| GraphSAGE embeddings (unsupervised, thesis loss) | 0.775 ± 0.011 | 0.832 ± 0.022 |
| Deep Graph Infomax embeddings | 0.822 ± 0.006 | 0.866 ± 0.010 |
| GraphSAGE (supervised) | 0.790 ± 0.006 | 0.881 ± 0.018 |
| GCN | 0.803 ± 0.011 | 0.880 ± 0.013 |
| APPNP (best) | 0.827 ± 0.009 | 0.890 ± 0.013 |
| Label propagation | 0.713 ± 0.000 | 0.851 ± 0.016 |
| Correct & Smooth (on LR) | 0.782 ± 0.000 | 0.886 ± 0.009 |

The full table (19 methods, five more classifiers) is in the README and `results/cora_summary.md`.

**Tuning** (30 Optuna trials per model and split, on validation): no graph model moved by more than one standard
deviation; only the features-only MLP improved clearly on the public split (0.572 → 0.609). node2vec with tuned
p, q, walks and learning rate: 0.705 public, 0.803 random — within noise of the default. node2vec's gap to the
GNNs is the method, not its settings.

**GraphSAGE loss variants:** the thesis's 1-hop loss, the paper's random-walk loss (full-batch) and the paper's
loss with neighbour sampling (25/10) are all within one standard deviation.

## 5. The thesis conclusions, checked

| Thesis conclusion | Verdict under the fair protocol |
|---|---|
| GraphSAGE is best (thesis 0.878) | **Partly.** Best of the thesis's methods, but classic GNNs (APPNP, SGC, GAT, GCN) and DGI are stronger, and Correct & Smooth ties the GNNs on the random split. |
| node2vec ≈ 0.80–0.84 (thesis) | **Lower once nothing is chosen on test:** 0.713 (public), 0.807 (random). Still well above bag-of-words on both. |
| Bag-of-words alone is a strong baseline (≈ 0.75–0.77) | **Holds** on the random split (0.751); much weaker with 140 labels (0.576). A tuned MLP adds a little. |
| Structural metrics alone are weak (0.30–0.53, thesis) | **Consistent with everything since:** on community-labelled graphs, structural features stay near chance (3.6, 3.9). Not re-run on Cora under the fair protocol. |
| Neighbour labels help a lot | **The thesis feature leaked test labels.** Rebuilt from training labels it is valid and, with many labels, lifts bag-of-words to about label propagation's level; with 140 labels it adds little. |
| Supervised ≈ unsupervised GraphSAGE | **Not quite:** supervised is clearly better with many labels (0.881 vs 0.832), only slightly better with 140 (0.790 vs 0.775). |
| node2vec runtime ≈ linear in \|V\| | **Holds**, also at fixed average degree (slope 1.03). |
| GraphSAGE near-linear | **Holds at fixed average degree** (full-batch slope 1.07). Under the thesis's fixed p its cost follows \|E\| ∝ n², slope 1.86: the "irregularity" in the thesis figure. |
| p/q make no measurable difference on Cora | **Holds**: tuned p = q = 0.25 is within noise of p = q = 1. |

## 6. The thesis's open questions

### BFS vs DFS (thesis notebooks; roadmap 3.6)

*Which graph property makes BFS- or DFS-biased walks preferable?* Community-labelled stochastic block models at
four homophily levels vs role-labelled graphs (shapes on a cycle, a perturbed version, barbells); node2vec at
q ∈ {0.25, 1, 4} vs structural features and GraphWave; balanced accuracy, 10 seeds (`results/bfs_dfs_summary.md`).

- On community graphs every q works and accuracy is set by homophily (0.99 at h = 0.9, near chance at h = 0.3);
  the three q values stay within one standard deviation at every level.
- On role graphs node2vec stays close to chance at every q; structural features (0.72–1.00) and GraphWave
  (0.84–1.00) succeed. This holds even for barbells, whose role labels are fairly homophilous (h = 0.68).
- **Answer:** the deciding property is whether labels follow proximity or structural position. BFS-like walks
  (q > 1) did *not* capture structural equivalence here, contrary to the node2vec paper's framing, at least with a
  window of 10 on walks of length 80.

### Graph properties vs methods (future work 2; roadmap 3.9)

One property at a time around a base synthetic graph, measured properties stored with every score
(`results/property_map_summary.md`):

- **Homophily** is the biggest lever. Edge-only methods go from worse than chance to near perfect. GCN falls below
  the features-only MLP under strong heterophily; GraphSAGE stays at the MLP's level.
- **Feature informativeness** is what GNNs add: with uninformative features they fall well below label
  propagation and node2vec; with moderate signal they win.
- **Density** helps every graph method; node2vec suffers most on sparse graphs.
- **Degree spread** hurts edge-only methods most.
- **Clustering:** inconclusive, confounded with a small homophily drop.

Real heterophilous graphs (roadmap 3.7, `results/heterophily_summary.md`) agree: on roman-empire (h = 0.05)
supervised GraphSAGE leads (0.754), the MLP is second (0.644), GCN (0.403) is below it and node2vec (0.156) is at
the majority level (0.140). On amazon-ratings every method stays close to the majority baseline.

### The other future-work points

| Thesis future work | Status |
|---|---|
| 1. Hyperparameter optimisation | Done (3.2): changes nothing beyond noise for graph models. |
| 2. Graph metrics ↔ performance | Done (3.9), above. |
| 3. Time-series graphs | Not started (parking lot: PyTorch Geometric Temporal). |
| 4. Efficient LSTM aggregator | Not pursued (low value on Cora). |
| 5. node2vec embeddings as features | Done (3.10): concatenating with bag-of-words beats bag-of-words alone and, with many labels, node2vec alone (0.823 vs 0.807); with 140 labels it is worse than node2vec alone (0.681 vs 0.713). GCN and DGI gain nothing from it. |
| 6. PecanPy | Done (3.5): per epoch about as fast as PyG; one gensim epoch matches our 40-epoch node2vec on Cora. |
| 7. Graph classification | Not started. |
| 8. Newer models | Classic GNNs (3.1), DGI (3.8), Correct & Smooth (1.4). |

## 7. Runtime

Erdős–Rényi graphs, one factor at a time (`results/runtime_slopes.md`). Log–log slopes at fixed average degree,
n ≥ 1000: node2vec epoch 1.03, full-batch GraphSAGE 1.07 (both degrees), neighbour-sampled GraphSAGE 1.37–1.52
(small graphs cap each batch's sampled neighbourhood). At fixed n, node2vec is flat in |E| (0.01), full-batch
GraphSAGE follows it (0.94). Under the thesis's p = 0.1: node2vec 1.05, full-batch GraphSAGE 1.86.

Absolute times are machine- and power-state-dependent (this MacBook in Low Power Mode is about twice as slow), so
only slopes are compared across runs.

## 8. Limitations

- One citation graph (Cora) for the main comparison; synthetic graphs and two heterophilous datasets for the rest.
- Defaults for most models; the 30-trial tuning budget is modest.
- The property map uses one base graph and 5 seeds: tendencies, not laws.
- struc2vec was not run (no maintained package for NumPy 2); GraphWave and structural features stand in.
- Our PyG node2vec often picked its last epoch, so 40 epochs may under-train it slightly; the gensim pipeline
  reaches similar accuracy in one epoch.

## 9. Changes since the thesis (short changelog)

- Label leak in the neighbour-label feature removed; a test guards it.
- Epoch and hyperparameter selection moved from test to validation.
- One split function, two split schemes, 10 seeds, results as CSV with the git commit.
- Runtime study redone without the density confound.
- New baselines: MLP, SGC, GCN, GAT, APPNP, label propagation, Correct & Smooth, DGI; GraphSAGE loss variants.
- New experiments: tuning, PecanPy, BFS vs DFS, heterophily, property map, structure + text.
- Python 3.12 / PyTorch 2.12 / PyG 2.8 with uv; CI on every PR; MIT licence; CITATION.cff; GitHub Pages site.
