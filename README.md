# Shallow vs deep node embeddings under a fair evaluation protocol

**node2vec vs GraphSAGE on Cora node classification, plus a runtime-scaling study. Upgraded from my 2025 ELTE
Mathematics BSc thesis into a reproducible research repo.**

[![CI](https://github.com/csabajozsef/thesis_coding/actions/workflows/ci.yml/badge.svg)](https://github.com/csabajozsef/thesis_coding/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue)
[![Code licence: MIT](https://img.shields.io/badge/code%20licence-MIT-green)](LICENSE)
[![Thesis licence: CC BY 4.0](https://img.shields.io/badge/thesis%20licence-CC%20BY%204.0-lightgrey)](#citation-and-licence)
[![Site](https://img.shields.io/badge/site-interactive%20results-1f6fd1)](https://csabajozsef.github.io/thesis_coding/)

**Interactive site:** <https://csabajozsef.github.io/thesis_coding/>: a p/q random-walk demo, a Cora embedding
explorer, and charts for every experiment below.

**Full write-up:** [`docs/report.md`](docs/report.md): each thesis conclusion checked under the fair protocol,
the answers to the thesis's open questions, and the limitations. How the upgrade was planned and done:
[`docs/ROADMAP.md`](docs/ROADMAP.md) (plan and session log), [`docs/DECISIONS.md`](docs/DECISIONS.md) (decision log),
[`docs/THESIS_MAP.md`](docs/THESIS_MAP.md) (map of the original repo).

The thesis ([PDF, Hungarian](/Full%20thesis%20-%20Gráfbeágyazások%20és%20alkalmazásaik.pdf);
[one-page English summary](/Thesis%20summary%20(English).pdf)) compared a *shallow* embedding (node2vec: random
walks + skip-gram, structure only) with a *deep* one (GraphSAGE: a graph neural network that also reads node
features). This repo re-runs that comparison under a protocol that fixes the original's weaknesses: shared splits,
model selection on validation only, no label leakage, 10 seeds, and every number written to `results/` by a script.
The thesis as submitted is tagged [`v1.0-thesis`](https://github.com/csabajozsef/thesis_coding/releases/tag/v1.0-thesis).

## Results

![Test accuracy per method and seed on both Cora splits](results/figures/cora_accuracy.png)

<!-- cora-table:start -->
Test accuracy on Cora, mean ± std over 10 seeds; best per split in bold. Generated from `results/cora_summary.csv` (commit 0e714dc, 704a2f3, 8f653d3, b029dbd, e35bd60) by `scripts/update_readme.py`.

| Method | Public split (140 labels) | Random 60/20/20 |
|---|---|---|
| Bag-of-words features | 0.576 ± 0.000 | 0.751 ± 0.011 |
| MLP on bag-of-words (end-to-end) | 0.572 ± 0.012 | 0.761 ± 0.014 |
| BoW + training-neighbour label counts | 0.594 ± 0.000 | 0.847 ± 0.021 |
| Label propagation | 0.713 ± 0.000 | 0.851 ± 0.016 |
| node2vec embeddings | 0.713 ± 0.009 | 0.807 ± 0.017 |
| GraphSAGE embeddings (unsupervised, thesis 1-hop loss) | 0.775 ± 0.011 | 0.832 ± 0.022 |
| GraphSAGE embeddings (paper loss, full-batch) | 0.775 ± 0.012 | 0.822 ± 0.015 |
| GraphSAGE embeddings (paper loss, sampled 25/10) | 0.764 ± 0.014 | 0.823 ± 0.018 |
| Deep Graph Infomax embeddings (self-supervised) | 0.822 ± 0.006 | 0.866 ± 0.010 |
| Bag-of-words ‖ node2vec (concatenated) | 0.681 ± 0.010 | 0.823 ± 0.013 |
| MLP on bag-of-words ‖ node2vec | 0.677 ± 0.021 | 0.826 ± 0.017 |
| GCN on bag-of-words ‖ node2vec | 0.786 ± 0.014 | 0.873 ± 0.019 |
| Bag-of-words ‖ DGI (concatenated) | 0.784 ± 0.007 | 0.846 ± 0.012 |
| SGC | 0.817 ± 0.007 | 0.872 ± 0.014 |
| GCN | 0.803 ± 0.011 | 0.880 ± 0.013 |
| GAT | 0.813 ± 0.010 | 0.886 ± 0.016 |
| APPNP | **0.827 ± 0.009** | **0.890 ± 0.013** |
| GraphSAGE (supervised, end-to-end) | 0.790 ± 0.006 | 0.881 ± 0.018 |
| Correct & Smooth (on LR) | 0.782 ± 0.000 | 0.886 ± 0.009 |
<!-- cora-table:end -->

Feature and embedding methods are scored with logistic regression, fixed in advance. The other five classifiers
(decision tree, random forest, gradient boosting, k-NN, MLP) are in
[`results/cora_summary.md`](results/cora_summary.md); the story notebook
[`notebooks/01_cora_results.ipynb`](notebooks/01_cora_results.ipynb) plots everything from `results/`.

**Tuned vs default.** Every end-to-end model gets the same tuning budget: 30 Optuna trials per split, chosen on
validation accuracy only, with trial 0 always the paper default. The tuned settings are then evaluated on all
10 seeds. node2vec never sees labels, so it gets one setting for both splits (mean validation accuracy over the two;
walks per node capped at the thesis value, so no trial costs more than the original). Its embeddings are scored with
logistic regression, as in the main table. p and q ≠ 1 use this repo's biased walker (`walks.py`), because PyG's
`Node2Vec` only samples unbiased walks.

<!-- cora-tuning:start -->
Test accuracy, mean ± std over 10 seeds. Tuned = best of the same Optuna budget per model, chosen on validation accuracy only (`scripts/tune.py`, configs in `configs/tuned/`). Generated from `results/cora_summary.csv` (commits 0e714dc, 7812fe3, 8f653d3, e31b429) by `scripts/update_readme.py`.

| Model | Public split (140 labels): default | tuned | Random 60/20/20: default | tuned |
|---|---|---|---|---|
| MLP on bag-of-words (end-to-end) | 0.572 ± 0.012 | 0.609 ± 0.014 | 0.761 ± 0.014 | 0.773 ± 0.014 |
| node2vec embeddings | 0.713 ± 0.009 | 0.705 ± 0.009 | 0.807 ± 0.017 | 0.803 ± 0.020 |
| SGC | 0.817 ± 0.007 | 0.817 ± 0.004 | 0.872 ± 0.014 | 0.878 ± 0.012 |
| GCN | 0.803 ± 0.011 | 0.811 ± 0.006 | 0.880 ± 0.013 | 0.875 ± 0.018 |
| GAT | 0.813 ± 0.010 | 0.804 ± 0.015 | 0.886 ± 0.016 | 0.881 ± 0.014 |
| APPNP | 0.827 ± 0.009 | 0.829 ± 0.009 | 0.890 ± 0.013 | 0.892 ± 0.014 |
| GraphSAGE (supervised, end-to-end) | 0.790 ± 0.006 | 0.791 ± 0.008 | 0.881 ± 0.018 | 0.884 ± 0.022 |
<!-- cora-tuning:end -->

**TL;DR**
- **The thesis's ranking holds:** GraphSAGE embeddings beat node2vec, which beats bag-of-words, on both splits.
- **GraphSAGE is not the strongest model; classic GNNs are.** With few labels (public split), APPNP, SGC, GAT and
  GCN, all with paper-default settings and untuned, beat supervised GraphSAGE by more than one standard deviation.
  With many labels (random split), APPNP, GAT, Correct & Smooth, supervised GraphSAGE and GCN are all within one
  standard deviation of each other.
- **Tuning doesn't change the picture.** With the same 30-trial budget per model, every graph model's test accuracy
  moved by less than one standard deviation (some slightly down: the validation gains were mostly fitting the one
  validation set used for tuning). Only the features-only MLP improves clearly, on the public split. node2vec
  doesn't improve either: tuning p, q, the walks and the learning rate picked p = q = 0.25 with a 10× learning rate,
  and its test accuracy stayed within noise of the default. (Caveat: tuning trials ran at most 20 epochs and the
  evaluation 40; at 40 epochs the default reaches about the tuned setting's validation accuracy, so the apparent
  tuning gain was mostly faster training.) node2vec's gap to the GNNs comes from the method, not its settings.
- **The thesis's simplified GraphSAGE loss was fine.** The thesis code trained unsupervised GraphSAGE on 1-hop
  edges; the paper's loss (random-walk co-occurrence positives, degree-weighted negatives), trained full-batch or
  with neighbour sampling (fan-outs 25/10), gives the same accuracy within one standard deviation.
- **Gluing structure onto text helps less than expected.** Concatenating node2vec embeddings with the
  bag-of-words features (each part standardised) always beats bag-of-words alone, and beats node2vec alone by about
  one standard deviation with many labels. With only 140 labels, though, the concatenation is clearly *worse* than
  node2vec alone: the 1,433 word features swamp the 128 embedding dimensions. Methods that already combine both
  gain nothing from it: GCN on the concatenation is no better than plain GCN, and bag-of-words + DGI is below DGI
  alone. Letting a GNN combine structure and text works better than gluing the two together.
- **A modern self-supervised method closes most of the gap.** Deep Graph Infomax (paper settings, no labels until
  the logistic-regression probe) is the best embedding method on both splits. With few labels it is on par with the
  supervised GNNs, within one standard deviation of the best (APPNP). With many labels it stays below them.
- **The graph is what helps.** Even tuned, an MLP on the same bag-of-words features stays below every method that
  uses the edges. Correct & Smooth (logistic regression plus two rounds of label
  propagation, no GNN at all) ties the GNNs on the random split.
- **The thesis's neighbour-label feature leaked test labels.** Rebuilt from training labels only it is valid. With
  many training labels (random split) it lifts bag-of-words to about the level of label propagation; with only 140
  labels it barely helps ([thesis-protocol version: `results/label_leak_fix.md`](results/label_leak_fix.md)).

## Runtime scaling

![Runtime per phase on Erdős–Rényi graphs, log-log](results/figures/runtime_scaling.png)

Medians of 5 repeats after a warm-up, one CPU thread, each phase timed separately. The slopes are the result; the
absolute seconds depend on the machine (this run was most likely on battery in macOS Low Power Mode, which roughly
halves single-thread speed; timing rows now record the power state). Slopes in
[`results/runtime_slopes.md`](results/runtime_slopes.md), plots in
[`notebooks/02_runtime_scaling.ipynb`](notebooks/02_runtime_scaling.ipynb).
- **At fixed average degree, both methods are linear in the number of nodes.** A node2vec epoch is dominated by
  skip-gram training (walk generation is under 1% of it); a full-batch GraphSAGE epoch is orders of magnitude
  cheaper. With neighbour sampling, GraphSAGE's per-epoch cost grows faster than linearly over this range because
  small graphs cap each batch's sampled neighbourhood; the slope falls towards 1 as graphs get larger.
- **node2vec's cost doesn't depend on the number of edges** (fixed n, growing density: flat), because it does a
  fixed amount of walking per node. Full-batch GraphSAGE's cost follows the number of edges.
- **This explains the thesis's runtime figure.** With p = 0.1 fixed, edges grow like n², so full-batch GraphSAGE
  looked roughly quadratic in n, while node2vec's "linear in n" was genuine (it ignores density).

### node2vec implementations: PecanPy vs PyG

Same walks (10 per node, length 80), window and dimension, one thread; numbers in
[`results/pecanpy_summary.md`](results/pecanpy_summary.md).
- **Per epoch, the two are close.** One PecanPy epoch (walks + one gensim Word2Vec pass) is slightly faster than
  one PyG `Node2Vec` epoch. Skip-gram training dominates both; PecanPy's walk generation is slower than PyG's.
- **The real difference is how many epochs are needed.** PecanPy's reference setup trains a single Word2Vec epoch
  and matches this repo's 40-epoch node2vec on Cora: same accuracy on the public split, slightly higher on the
  random split. This repo's node2vec usually picked its last epoch on validation, so it was still learning.
- Biased walks (p = 0.5, q = 2) cost PecanPy almost nothing extra, and this repo a few seconds per epoch (its own
  walker runs batch by batch inside the training loop). PecanPy's SparseOTF mode needs no preprocessing.

## BFS vs DFS: which graph property decides?

The thesis left this question open. node2vec's q parameter makes walks stay near the start node (q > 1,
BFS-like) or move outward (q < 1, DFS-like). The node2vec paper links the first to nodes with similar *roles* and
the second to nodes in the same *community*. This experiment tests both on synthetic graphs:
- **community labels:** stochastic block models at four homophily levels;
- **role labels:** house, fan and star shapes on a cycle, a version with random extra edges, and barbells.

![Balanced accuracy, graph × method](results/figures/bfs_dfs_heatmap.png)

10 seeds, balanced accuracy (chance = 1 / number of classes); numbers in
[`results/bfs_dfs_summary.md`](results/bfs_dfs_summary.md), plots in
[`notebooks/03_bfs_dfs.ipynb`](notebooks/03_bfs_dfs.ipynb).
- **What decides is whether labels follow proximity or position, not q.** On community graphs node2vec works at
  every q, and its accuracy is set by homophily: near perfect at high homophily, close to chance at the lowest
  level. The three q values stay within one standard deviation of each other at every level.
- **On role graphs node2vec fails at every q**: close to chance, far below the role methods, while structural features and GraphWave classify
  roles well (GraphWave perfectly on the unperturbed graphs, and best with random extra edges too). This holds
  even for the barbells, whose role labels are fairly homophilous: nodes with the same role sit in different
  components, and walks never connect them.
- **BFS-like walks did not capture structural equivalence here.** With a window of 10 on walks of length 80, both
  settings see roughly the same neighbourhood. A much smaller window might separate them; that was not tested,
  and neither were tuning or struc2vec (no maintained package runs on NumPy 2).

## Which graph properties help which method?

The thesis's second open question. Synthetic graphs (degree-corrected stochastic block model with Gaussian class
features, 1,000 nodes, 4 classes) change **one property at a time** around a base graph; every graph's properties
are measured, and the plots use the measured values. 5 seeds per graph, random 60/20/20 split. Numbers in
[`results/property_map_summary.md`](results/property_map_summary.md), plots in
[`notebooks/04_property_map.ipynb`](notebooks/04_property_map.ipynb).

![Accuracy against each graph property](results/figures/property_map_lines.png)

- **Homophily is the biggest lever.** Edge-only methods (label propagation, node2vec) go from worse than chance on
  strongly heterophilous graphs to near perfect on homophilous ones. GCN also falls below the features-only MLP when
  most neighbours have other labels; supervised GraphSAGE stays at about the MLP's level there, matching the
  roman-empire result below.
- **Informative features are what GNNs add.** With uninformative features, GCN and GraphSAGE fall well below label
  propagation and node2vec, which ignore features. Once features carry moderate signal, the GNNs win.
- **Density helps every graph method.** node2vec suffers most on very sparse graphs; at high average degree,
  structure alone is enough.
- **Heterogeneous degrees hurt edge-only methods most.** Label propagation and node2vec lose more than GCN as the
  degree spread grows, more than the slight drop in homophily that comes with it explains.
- **Clustering: inconclusive.** Raising clustering lowered every graph method a little, but the rewiring also
  lowered homophily slightly, and that alone could explain the drop.
- **A role method doesn't help with community labels.** Structural features stay near chance throughout, which
  confirms the BFS vs DFS result: role and community information are different things.
- So "GraphSAGE won on Cora" becomes: **GNNs win when features are informative and homophily is moderate to high;
  structure-only methods hold up when features are weak; under strong heterophily, only methods that keep a node's
  own features separate from its neighbours' (MLP, GraphSAGE) survive.** One base graph, untuned defaults, many
  training labels: a map of tendencies, not a law.

## Beyond Cora: heterophilous graphs

Does "GraphSAGE beats node2vec" hold on graphs where neighbours usually have *different* labels? Two PyG
`HeterophilousGraphDataset` graphs: amazon-ratings (moderately heterophilous) and roman-empire (strongly), with
Cora as the reference. Each dataset's own fixed splits, 10 seeds, the Cora default settings, no tuning. Numbers in
[`results/heterophily_summary.md`](results/heterophily_summary.md).
- **Supervised GraphSAGE beats node2vec on all three graphs**, and is the best method on both heterophilous ones.
- **Unsupervised GraphSAGE beats node2vec on Cora and roman-empire, but not on amazon-ratings**, where node2vec is
  slightly ahead and every method stays close to the majority-class baseline.
- **On roman-empire, structure-only node2vec is no better than the majority class**, and GCN falls below the
  features-only MLP. GraphSAGE keeps a node's own features separate from its neighbours' average; GCN mixes them,
  which hurts when most neighbours belong to another class.
- These are untuned Cora settings. Published results with tuned, deeper models are higher, so read this as
  "do the Cora conclusions transfer as they are", not as best achievable accuracy.

## Quick start

```bash
git clone https://github.com/csabajozsef/thesis_coding.git && cd thesis_coding
uv sync                                         # Python 3.12 environment from uv.lock (uv fetches Python if needed)
uv run pytest                                   # tests (~5 s)
uv run python scripts/run_cora.py --quick       # Cora table, 3 seeds (~8 min on a laptop CPU)
uv run python scripts/run_cora.py               # full table, 10 seeds (~70 min)
```

Needs only [uv](https://docs.astral.sh/uv/); everything runs on CPU. `--quick` writes `results/*_quick.*`
(git-ignored), so it never overwrites the committed results.

## Repository structure

```
src/thesis_embeddings/   the package
  splits.py              make_splits(data, seed, scheme): the one source of train/val/test masks
  models.py              node2vec, GraphSAGE (unsupervised and supervised), DGI, selection on validation
  label_methods.py       label propagation, Correct & Smooth
  features.py            leak-free neighbour-label feature (training labels only)
  evaluate.py            the one classifier/evaluation loop
  pipeline.py            the Cora fair-protocol run for one seed
  legacy_protocol.py     the thesis's own protocol, for the re-run
  results.py, summary.py CSV rows (with git commit) and mean ± std summaries
scripts/                 everything that produces results/ (see Experiments)
configs/default.yaml     seeds, split schemes, epochs, paths
results/                 committed CSV/Markdown outputs and figures
notebooks/               story notebooks: read results/, never train
legacy/                  the original thesis notebooks (import and path fixes only)
tests/                   pytest, run by CI on every pull request
site/                    the GitHub Pages site (static; reads site/data/*.json exported from results/)
docs/                    report.md (write-up), ROADMAP.md, DECISIONS.md, THESIS_MAP.md
```

## Experiments

**Cora under the fair protocol.** Every method gets the same masks from `make_splits`: the Planetoid public split
(140 / 500 / 1000 labelled nodes) and a stratified random 60/20/20 split. Embedding epochs are chosen by validation
accuracy, supervised GraphSAGE early-stops on validation, and test is scored once per run. 10 seeds.
`uv run python scripts/run_cora.py` → `results/cora_runs.csv` (one row per method × classifier × split × seed ×
metric) and `results/cora_summary.csv` / `.md`.

**Thesis re-run.** The original protocol (one seed, random 80/20 split, scikit-learn defaults), re-run with today's
stack and compared with the thesis's Table 2.1, column by column.
`uv run python scripts/run_legacy.py` → `results/legacy_thesis.csv`;
`uv run python scripts/compare_legacy.py` → [`results/legacy_vs_thesis.md`](results/legacy_vs_thesis.md).

**Neighbour-label leak fix.** The same protocol with the neighbour-label feature rebuilt from training labels only,
plus label propagation and Correct & Smooth. `uv run python scripts/run_label_leak_fix.py` →
[`results/label_leak_fix.md`](results/label_leak_fix.md).

**Runtime scaling on Erdős–Rényi graphs.** One factor at a time: fixed average degree (5, 20) with n from 10² to
10⁵ (node2vec to 3·10⁴), fixed n with growing density, and the thesis's fixed p = 0.1.
`uv run python scripts/run_scaling.py` → `results/runtime.csv` (every repeat), `results/runtime_summary.csv`
(median, IQR) and [`results/runtime_slopes.md`](results/runtime_slopes.md). The thesis version is in
`legacy/experiment_two/`.

**PecanPy comparison.** `uv sync --project envs/pecanpy` (a separate environment: PecanPy needs NumPy < 2), then
`uv run python scripts/run_pecanpy.py` → `results/pecanpy_timing.csv`, PecanPy rows in `results/cora_runs.csv` and
[`results/pecanpy_summary.md`](results/pecanpy_summary.md). It replaces the unfinished
`legacy/experiment_two/time_pecanpy.ipynb`.

**Heterophily check.** `uv run python scripts/run_heterophily.py` (~90 min; downloads roman-empire and
amazon-ratings into `data/heterophilous/`) → `results/heterophily_runs.csv` and
[`results/heterophily_summary.md`](results/heterophily_summary.md).

**Property map.** `uv run python scripts/run_property_map.py` (~35 min) → `results/property_map.csv` (one row
per graph × method × seed, with the graph's measured properties) and
[`results/property_map_summary.md`](results/property_map_summary.md).

**BFS vs DFS.** `uv run python scripts/run_bfs_dfs.py` (~30 min) → `results/bfs_dfs_runs.csv` and
[`results/bfs_dfs_summary.md`](results/bfs_dfs_summary.md). Graph generators are in
`src/thesis_embeddings/synthetic.py`, GraphWave and structural features in `structural.py`, and node2vec
(own walker + gensim skip-gram) in `walks.py`.

## Reproducibility

- **Seeds:** `configs/default.yaml` (0–9; 0–2 with `--quick`), applied through `thesis_embeddings.utils.set_seed`.
- **Splits:** only `make_splits`; the same masks go to every method and classifier.
- **Determinism:** torch runs on **one CPU thread** by default (`--threads 1`). With more threads, full-batch
  GraphSAGE is not bit-reproducible; `tests/test_determinism.py` guards this. On a fixed thread setting, re-runs
  reproduce exactly.
- **Provenance:** every result row records the git commit it was produced at (`-dirty` if there were uncommitted
  changes). The README table is generated from `results/cora_summary.csv`, and a test fails if the two disagree.
- **Environment:** Python 3.12, PyTorch 2.12.1, PyTorch Geometric 2.8.1, pyg-lib 0.7.0, pinned in `uv.lock` for
  macOS (Apple silicon) and Linux. The committed results were produced on a MacBook CPU.
- **Biased walks:** PyG's `Node2Vec` samples only unbiased walks (p = q = 1), so p, q ≠ 1 use this repo's walker
  (`walks.py`, tested against PyG's walks at p = q = 1). A test will notice when PyG supports biased walks itself.

## Changes since the thesis

An honest changelog. The thesis version stays available as `v1.0-thesis`.

- **Label leak removed.** The thesis's neighbour-label feature averaged the *true* labels of all neighbours, test
  nodes included, and treated class IDs as numbers. It is now a count of each class among *training* neighbours. A
  test scrambles the test labels and checks that the feature doesn't change.
- **No selection on test.** The thesis kept node2vec's epoch with the best *test* accuracy. Epochs and early
  stopping now use a validation set.
- **One protocol, repeated.** The thesis trained the GNNs on the public split and then scored their embeddings on a
  different random 80/20 split, with one seed. Now one split function feeds every method, there are two standard
  schemes, and results are 10 seeds with mean ± std.
- **Stronger baselines.** Label propagation, Correct & Smooth and supervised GraphSAGE were added.
- **Runtime study confound fixed.** The thesis's Erdős–Rényi graphs used a fixed edge probability p = 0.1, so graphs
  got denser as they grew and node count was confounded with edge count. The redo varies one factor at a time,
  times phases separately, and repeats every measurement (see *Runtime scaling*).
- **Engineering.** Notebooks became a package plus scripts, the environment is pinned with uv, tests run in CI, and
  Windows-only paths are gone.

## Citation and licence

If you use this code, please cite it via GitHub's **"Cite this repository"** button (from
[`CITATION.cff`](CITATION.cff)). The code is licensed under the [MIT licence](LICENSE). The thesis PDFs in the repository
root (`Full thesis - Gráfbeágyazások és alkalmazásaik.pdf`, `Thesis summary (English).pdf`) are not covered by the MIT
licence; they are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Acknowledgements

This repo builds on my BSc thesis *Gráfbeágyazások és alkalmazásaik* (*Graph embeddings and their applications*),
Eötvös Loránd University (ELTE), Faculty of Science, 2025, supervised by **Dr. András Lukács** (Department of
Computer Science). The core methods are from [node2vec](https://arxiv.org/abs/1607.00653) (Grover & Leskovec, 2016)
and [GraphSAGE](https://arxiv.org/abs/1706.02216) (Hamilton, Ying & Leskovec, 2017); the full bibliography is at the
end of the thesis.
