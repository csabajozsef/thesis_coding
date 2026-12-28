# Roadmap — thesis_coding upgrade

The plan for turning the 2025 thesis repo into a reproducible, English-language research repo with an interactive
site. Built from `docs/THESIS_MAP.md` (what exists) and a literature/tooling review done in December 2026
(references at the bottom).

**How to use this file**
- Work top to bottom. One item = one branch = one PR (see `CLAUDE.md`).
- Tick the checkbox when the PR is merged and add the PR number.
- Each item has: **Goal**, **Steps**, **Done when** (acceptance criteria), **You'll learn** (the git/terminal/dev
  skill it practises) and an effort estimate: S = an evening, M = a few evenings, L = a week or more.
- Claude Code: if an item turns out bigger than its estimate, stop and propose splitting it.

---

## Decisions to make (before or during Phase 0)

| # | Decision | Recommendation | Why it matters |
|---|---|---|---|
| D1 | Working environment | **Decided: MacBook (macOS), Terminal with zsh, tools via Homebrew.** | macOS is Unix-like, so the commands you learn carry over to Linux servers. |
| D2 | DOI (permanent citation ID via Zenodo) | **Decided: no.** `CITATION.cff` still gives a "Cite this repository" button. A DOI can be added later for a future release if ever needed. | Keeps setup simple. |
| D3 | Licence | **MIT** for code, **CC BY 4.0** for the thesis PDF and figures (state both in the README). | Others can reuse and cite. |
| D4 | Where the site lives | A `site/` folder deployed by a GitHub Pages Actions workflow (keeps `docs/` for Markdown docs). | Simple, no build tools needed. |

---

## Phase 0 — Setup (mostly you, with Claude Code coaching)

- [x] **0.1 Tools** · S — done 2026-12-20 (no PR needed)
  - Install Homebrew if missing, then git, GitHub CLI (`gh`) and uv with `brew install`; install Claude Code.
    Run `gh auth login`.
  - Configure git: `git config --global user.name`, `user.email`, `init.defaultBranch main`.
  - **Done when:** `git --version`, `gh auth status`, `uv --version` and `claude --version` all work in your terminal.
  - **You'll learn:** installing CLI tools, PATH, authenticating the GitHub CLI.

- [x] **0.2 Freeze the original** · S — done 2026-12-20: tag + release `v1.0-thesis`
  - Clone the repo, then `git tag -a v1.0-thesis -m "Thesis as submitted (2025)"` on the current `main` commit and
    `git push origin v1.0-thesis`. Optionally create a GitHub Release from the tag (`gh release create v1.0-thesis`)
    with the thesis PDF attached.
  - **Done when:** the tag is visible on GitHub under Tags.
  - **You'll learn:** annotated tags, pushing tags, what a release is.

- [x] **0.3 Add the hand-over files** · S — done differently 2026-12-20: `CLAUDE.md` pushed straight to `main`
  (`69a0a04`, no PR); `docs/ROADMAP.md` and `docs/THESIS_MAP.md` kept **private** via `docs/` in `.gitignore`
  (decision: revisit before 4.3, which needs a public `docs/report.md`). First real branch → PR loop moves to 1.1.
  - Add `CLAUDE.md`, `docs/THESIS_MAP.md` and `docs/ROADMAP.md`. Commit, push, open a PR with `gh pr create`,
    review the diff on GitHub, merge.
  - **Done when:** the three files are on `main`.
  - **You'll learn:** the full branch → commit → push → PR → merge loop. This is the loop you'll repeat ~25 times.

- [x] **0.4 Turn the roadmap into GitHub issues** (optional) · S — **won't do** (closed 2026-12-28): its purpose was
  tracking Phase 1–2, which was finished without issues; this file and the PRs are the record.
  - Claude Code drafts one `gh issue create` command per Phase 1–2 item (title, body = Goal + Done when, label
    `phase-1` / `phase-2`). You review and run them. Link each PR to its issue with `Closes #N`.
  - **Done when:** issues exist and are on a GitHub Project board (To do / In progress / Done).
  - **You'll learn:** issues, labels, linking PRs, a kanban board — your PM skills, in GitHub.

---

## Phase 1 — Easy wins: make it run, make the numbers trustworthy

- [x] **1.1 Make it install and run** · S — PR #1 (1.1a `chore/uv-packaging`, environment) + PR #2 (1.1b
  `chore/package-legacy`, package + `legacy/` move + notebook imports). Exception: `time_pecanpy.ipynb` import cell
  fails by design (PecanPy not installed, see CLAUDE.md).
  - **Goal:** a fresh clone installs with one command and imports work.
  - **Steps:**
    - Replace the UTF-16 Windows `requirements.txt` with `pyproject.toml` + `uv.lock`: Python 3.12, `torch` 2.12.x,
      `torch-geometric` 2.8.x, `pyg-lib`, scikit-learn, networkx, pandas, matplotlib, seaborn, plotly, gensim,
      pecanpy, optuna, pyyaml, pytest (dev). Verify current compatible versions first; drop Windows-only and Jupyter
      plumbing packages; add `ipykernel` as a dev dependency.
    - Turn `src/` into an installable package `src/thesis_embeddings/` (move the five modules, fix the
      `modules.` imports, remove the import-time side effects in `train_n2v.py`).
    - `git rm -r --cached src/__pycache__`; extend `.gitignore` (`__pycache__/`, `.venv/`, `.ipynb_checkpoints/`).
    - `git mv` all original notebooks into `legacy/` (keep the `experiment_one/`, `experiment_two/`,
      `unfinished_experiments/` sub-folders; the three top-level demo duplicates go to `legacy/demos/`). Fix only
      their import cells so they use `thesis_embeddings`.
    - Fill in the **Commands** section of `CLAUDE.md`.
  - **Done when:** in a fresh clone, `uv sync` succeeds; `uv run python -c "import thesis_embeddings"` works; the
    import cell of every legacy notebook runs; `git ls-files | grep pycache` is empty.
  - **You'll learn:** virtual environments, `pyproject.toml`, lock files, `git mv` vs moving files by hand,
    `git rm --cached`.

- [x] **1.2 Paths, config and seeds** · S — `chore/config-seeds`, PR #3
  - **Goal:** nothing depends on `C:\Users\csaba\…` or on which folder you start Jupyter in.
  - **Steps:** `configs/default.yaml` (data dir, results dir, seeds list, split scheme); a `paths.py` helper using
    `pathlib` relative to the repo root; one `set_seed(seed)` helper (Python, NumPy, torch, PyG `seed_everything`);
    replace every hard-coded path in legacy notebooks with these helpers.
  - **Done when:** `git grep -nF 'C:\Users'` finds nothing; data downloads to `data/` under the repo root from any
    working directory.
  - **You'll learn:** config files, relative vs absolute paths, `git grep`.

- [x] **1.3 Legacy reproduction run** · S–M — `exp/legacy-reproduction`, PR #4
  - **Goal:** know which differences later come from the new environment and which from the protocol fixes.
  - **Steps:** a script that runs the **original** protocol (as in the thesis: one seed 42, 80/20 split, default
    classifiers) for bag-of-words, node2vec and **unsupervised GraphSAGE with the mean aggregator** (the thesis column
    that no saved notebook output shows), writing `results/legacy_thesis.csv`. Compare with thesis Table 2.1 in a short
    `results/legacy_vs_thesis.md`.
  - Check node2vec speed first: the original took ~70–185 s per epoch on CPU. If it's still that slow, use fewer epochs
    and say so.
  - **Done when:** the CSV exists and the comparison note lists differences per column.
  - **You'll learn:** running long jobs from the terminal, writing results to files instead of reading notebooks.

- [x] **1.4 Fix the neighbour-label leak** · S — `fix/label-leak`, PR #5
  - **Goal:** the "neighbours' average label" feature uses only training labels.
  - **Steps:** rebuild it as a label-propagation feature: for each node, the class distribution (one-hot counts, not
    the mean of class IDs) of its **training** neighbours; val/test labels count as unknown. Add plain label
    propagation and Correct & Smooth (`torch_geometric.nn.models.CorrectAndSmooth`) as baselines.
  - **Done when:** a test proves that changing test-node labels doesn't change any feature; the new numbers are in
    `results/`.
  - **You'll learn:** what data leakage is and how to test for it.

- [x] **1.5 One split for everything; select on validation** · S–M — `fix/splits-validation`, PR #6
  - **Goal:** every method sees the same train/val/test masks, and nothing is chosen on test.
  - **Steps:** `splits.make_splits(data, seed, scheme)` with schemes `public` (Planetoid) and `random_60_20_20`
    (stratified). GNNs train on train and early-stop on val. node2vec picks its epoch on the validation accuracy of the
    downstream classifier. sklearn classifiers fit on train and score once on test. Remove "keep the best test epoch"
    from the node2vec training loop.
  - **Done when:** a test asserts the masks are disjoint and cover all nodes; `git grep` finds no model selection on
    `test_mask`.
  - **You'll learn:** train/val/test discipline; reading a diff carefully in a PR review.

- [x] **1.6 Many seeds, mean ± std, results as files** · S–M — `feat/multi-seed-results`, PR #7
  - **Goal:** headline numbers with error bars, produced by a script.
  - **Steps:** wrap the Cora pipeline as `run(config, seed) -> dict`; loop over 10 seeds × both split schemes; append
    rows to `results/cora_runs.csv` (method, classifier, scheme, seed, accuracy, runtime, commit hash); write
    `results/cora_summary.csv` with mean ± std; `--quick` = 3 seeds.
  - **Done when:** one command regenerates both CSVs; a table of mean ± std is pasted into the PR description.
  - **You'll learn:** scripts with arguments, CSV as the source of truth, PR descriptions that show evidence.

---

## Phase 2 — Foundation: clean code, tests, a README people want to read

- [x] **2.1 One evaluation function** · S — `chore/evaluate-module`, PR #8 (+ fix PR #9: deterministic training)
  - Move the copy-pasted "train 7 sklearn classifiers" block into `evaluate.evaluate_embeddings(X, y, masks)` and call
    it everywhere.
  - **Done when:** no notebook or script contains its own classifier loop; results unchanged within noise.
  - **You'll learn:** refactoring safely (same output before and after).

- [x] **2.2 Scripts for runs, notebooks for stories** · M — `chore/scripts-notebooks`, PR #10
  - `scripts/run_cora.py` (and later `run_scaling.py`, `run_bfs_dfs.py`) with `--config` and `--quick`; new
    `notebooks/01_cora_results.ipynb` that only reads `results/` and plots.
  - **Done when:** the README quick-start commands reproduce the Cora table end to end.
  - **You'll learn:** command-line interfaces (`argparse`), separating compute from presentation.

- [x] **2.3 Tests and continuous integration** · M — `chore/tests-ci`, PR #11
  - `tests/` with pytest: tiny-graph smoke test (2 epochs, correct shapes), split disjointness, no-label-leak, and
    **"node2vec walks change with q"** (compare return/outward step frequencies for q = 0.25 vs q = 4 with PyG
    `Node2Vec`; if they don't differ, mark the PyG path as unsupported for biased walks and use PecanPy).
  - `.github/workflows/ci.yml`: `astral-sh/setup-uv`, `uv sync --locked`, `uv run pytest` on every PR.
  - **Done when:** the CI badge is green on `main`; a PR with a broken test shows red.
  - **You'll learn:** automated tests, GitHub Actions, reading CI logs.

- [x] **2.4 README, licence, citation** · S — `docs/readme`, PRs #13, #14, release v1.1.0 (2026-12-21)
  - **First:** re-run `scripts/run_cora.py` (10 seeds, 1 thread) so the README table is bit-reproducible (decided
    2026-12-20).
  - New README following the outline in the appendix below; `LICENSE` (MIT); `CITATION.cff`; licence note for the
    PDF (CC BY 4.0). Publish release `v1.1.0` when the Phase 1–2 work is merged. No DOI (D2).
  - **Done when:** GitHub shows "Cite this repository"; badges render; the results table comes from
    `results/cora_summary.csv`.
  - **You'll learn:** Markdown, shields.io badges, releases.

---

## Phase 3 — Science: fair comparisons and the new contributions

- [x] **3.1 Classic baselines** · M — `exp/baselines`, PR #15
  - Same splits and seeds: MLP (features only), label propagation, Correct & Smooth, SGC, GCN, GAT, APPNP, supervised
    GraphSAGE. (GCN was already in `legacy/experiment_one/gcn.ipynb`, just not in the thesis table.)
  - **Done when:** all rows are in `results/cora_summary.csv`.

- [x] **3.2 Fair, light tuning** · M — `exp/tuning`, PRs #16 (supervised), #17 (node2vec)
  - Optuna (or a small grid) per model on validation accuracy, **same budget for every model**: hidden size, dropout,
    learning rate, weight decay, layers; node2vec p, q, walk length, context size.
  - **Done when:** tuned configs saved in `configs/tuned/`; tuned results reported next to defaults.

- [x] **3.3 Faithful GraphSAGE embeddings** · M — `exp/graphsage-faithful`, PR #18
  - Unsupervised loss with **random-walk co-occurrence** positives + negative sampling (as in the paper), trained with
    `NeighborLoader` (fan-outs [25, 10]) as well as full-batch; compare with the 1-hop-edge version from the thesis code.
  - **Done when:** the three variants are compared in `results/`.

- [x] **3.4 Redo the runtime study** · M — `exp/runtime-scaling`, PR #19
  - (a) G(n, p = c/n) with **fixed average degree** c ∈ {5, 20}, n from 10² to 10⁵; (b) fixed n, varying density.
  - Time phases separately: walk generation, skip-gram training, GNN epoch (full-batch vs `NeighborLoader`). Warm-up,
    ≥5 repeats, median and IQR, fixed thread count. Log–log plots with fitted slopes, written to
    `results/runtime.csv`.
  - **Done when:** the slope table shows whether each method is linear in |V| at fixed degree, and the old
    fixed-p = 0.1 result is explained (it tracked |E|, not |V|).

- [x] **3.5 PecanPy comparison** · S–M — `exp/pecanpy`, PR #20
  - Same graphs and walk settings: PecanPy PreComp vs SparseOTF vs PyG `Node2Vec` (if biased walks pass 2.3). Time and
    Cora accuracy. Finishes the abandoned `legacy/experiment_two/time_pecanpy.ipynb`.

- [x] **3.6 The BFS vs DFS 2×2 experiment** · M–L — `exp/bfs-dfs`, PR #21
  - Your open thesis question: *which graph property makes BFS- or DFS-biased walks preferable?*
  - Graphs: **community-labelled** (stochastic block model, sweeping p_in/p_out to sweep homophily) × **role-labelled**
    (GraphWave-style house/fan/star shapes on a cycle, perturbed versions, barbell graphs).
  - Methods: node2vec with q ∈ {0.25, 1, 4} (p = 1); baselines: degree/clustering features, struc2vec, GraphWave.
  - Report accuracy against edge homophily (`torch_geometric.utils.homophily`).
  - Hypothesis from the literature: on community graphs any q works; on role graphs node2vec fails at every q (its
    context window is local), and role methods or structural features win. Note: secondary sources disagree on which
    q maps to "structural equivalence"; go by the original node2vec paper and your own results.
  - **Done when:** a heat-map (graph type × method) and a short write-up answering the question.

- [x] **3.7 Heterophily check** · S–M — `exp/heterophily`, PR #22
  - Run the best pipeline on roman-empire and amazon-ratings (PyG `HeterophilousGraphDataset`) to see whether
    "GraphSAGE > node2vec" holds outside Cora.

- [x] **3.8 Self-supervised GNN baseline** · M — `exp/dgi`, PR #23
  - Deep Graph Infomax (built into PyG) as the modern unsupervised deep counterpart to node2vec. GraphMAE optional.

- [x] **3.9 Graph properties → model performance map** · M–L — `exp/property-map`, PR #24
  - **Goal:** answer future-work point 2 from the thesis: *which graph properties help or hurt which method?*
  - **Steps:**
    - Reuse the 3.6 generators and add a controlled sweep that varies **one property at a time** while keeping
      the others roughly fixed: edge homophily, average degree (density), clustering coefficient, degree spread
      (e.g. degree-corrected SBM or a power-law vs Poisson degree sequence), and label informativeness of the features
      (how much the node features alone predict the class: from pure noise to strongly predictive).
    - Measure each generated graph's actual properties (`torch_geometric.utils.homophily`, networkx clustering,
      degree statistics) and store them next to the scores. Don't trust the generator's target values.
    - Run a fixed method set on every graph: MLP (features only), node2vec, GCN, GraphSAGE, label propagation, and
      one role method (from 3.6). Use 3.2's tuned configs or a small fixed budget, and 5 seeds per graph.
    - Output `results/property_map.csv` (one row per graph × method × seed, with all measured properties) and plots:
      one line chart per property (score vs property, one line per method), plus a summary heat-map of which method
      wins in which region.
  - **Done when:** a short write-up states, for each property, which methods gain or lose as it changes, backed by
    the plots; the 3.6 BFS/DFS answer is cross-checked against it.
  - **Why it matters:** it turns "GraphSAGE won on Cora" into "GraphSAGE wins when features are informative and
    homophily is high; node2vec holds up when features are weak", or whatever the data shows. Your
    thesis wanted this, and it's also the best story for the site (an interactive "pick a graph, see who wins" chart).
  - **Laptop budget:** keep graphs at 500–2,000 nodes and the sweep at ~5 values per property; run with `--quick`
    first. Estimate the runtime before the full run.

- [x] **3.10 Structure + text: combining embeddings with features** · S — `exp/concat-features`, PR #25
  - **Goal:** test the idea from the thesis conclusion: attach node2vec embeddings to the bag-of-words features.
  - **Steps:** on Cora, with the same splits and seeds, compare bag-of-words alone, node2vec alone,
    `[bag-of-words ‖ node2vec]` (concatenated, each part standardised), and `[bag-of-words ‖ node2vec]` fed to an MLP
    and to a GCN as input features. Optionally add DGI embeddings (3.8) in place of node2vec.
  - **Done when:** rows in `results/cora_summary.csv` show whether structure + text beats either alone, and by how much
    relative to the error bars.
  - **Why it matters:** a cheap, clear question with a likely positive answer, and a link between your two
    original pipelines (tabular and embedding).

---

## Phase 4 — Visibility: the site and the write-up

- [x] **4.1 Export site data** · S — `feat/site-data`, PR #26
  - `scripts/export_site_data.py` writes `site/data/cora_points.json` (per node: id, class, split, degree; per method:
    2-D UMAP and t-SNE coordinates and correct/incorrect), `results_summary.json`, `runtime.json`, later
    `bfs_dfs.json` and `property_map.json`, plus `vectors.tsv` + `metadata.tsv` for the TensorFlow Embedding Projector.

- [x] **4.2 GitHub Pages site** · M — `feat/site`, PR #27 + #28; live at https://csabajozsef.github.io/thesis_coding/
  - Stack: plain `index.html` + `app.js`, Plotly.js from a CDN, static JSON, no build step; deployed by a Pages
    Actions workflow (D4). Optional graph view with sigma.js (MIT). Avoid Cosmograph (non-commercial licence).
  - Sections:
    1. Hero: one sentence + headline results table (mean ± std).
    2. What is a node embedding: short text + links to Distill's *A Gentle Introduction to GNNs* and *Understanding
       Convolutions on Graphs*.
    3. **Random walks with p and q:** live JS demo on Zachary's karate club or Les Misérables, with p/q sliders, a
       step button, and a bar chart of return / same-distance / outward steps over 1,000 walks.
    4. **Cora embedding explorer:** Plotly scatter, method dropdown (node2vec / GraphSAGE / DGI / raw BoW), colour by
       class, hover with id, class, degree, correct/incorrect.
    5. BFS vs DFS results (after 3.6) and **"Which method wins on which graph?"** (after 3.9): pick a property
       on a slider, see each method's score change.
    6. Runtime scaling: log–log charts with toggles for fixed-degree vs fixed-p and full-batch vs sampled.
    7. Reproduce it: `uv` commands + repo link.
  - **Done when:** the site is live at `https://csabajozsef.github.io/thesis_coding/` and linked from the README.
  - **You'll learn:** static sites, GitHub Pages, a bit of JavaScript.

- [x] **4.3 English write-up** · M — `docs/report.md` (written privately, published with all of docs/ on 2026-12-22)
  - `docs/report.md`: the upgraded protocol, results, the BFS/DFS answer, and a "changes since the thesis" section.
    Use the conclusions table in the appendix as the starting checklist.

---

## Parking lot (deliberately deferred)

- LSTM aggregator: use PyG's built-in `SAGEConv(aggr="lstm")` if ever; low value on Cora.
- `torch.compile` timing trial: little gain expected on CPU-sized graphs.
- Spatio-temporal / sensor graphs: PyTorch Geometric Temporal (Chickenpox Hungary, then METR-LA) — your stated
  future interest; a good follow-up project.
- Graph classification (GIN on MUTAG). Embeddings-as-features moved into item 3.10.
- LLM-based node features (TAPE, GLEM) and graph foundation models: cite as related work.

---

## Appendix A — README outline (for item 2.4)

1. Title + one-line pitch: "Shallow vs deep node embeddings (node2vec vs GraphSAGE) under a fair evaluation
   protocol — upgraded from my 2025 ELTE BSc thesis."
2. Badges: CI, Python version, licence, link to the site.
3. Headline figure (embedding scatter PNG or a short GIF of the p/q demo) + results table with mean ± std and number
   of seeds.
4. TL;DR: three bullets, updated as experiments land.
5. Quick start: clone, `uv sync`, `uv run python scripts/run_cora.py --quick`, `uv run pytest` (with expected
   laptop runtime).
6. Repository structure tree.
7. Experiments: one short subsection each (protocol, command, output file).
8. Reproducibility notes: seeds, splits, hardware, pinned versions, known issues.
9. Changes since the thesis: honest changelog (leak, epoch selection, splits, ER confound).
10. Citation (`CITATION.cff`) and licence (MIT code, CC BY 4.0 PDF).
11. Acknowledgements: the original Hungarian thesis and supervisor, Dr. Lukács András.

READMEs worth imitating: PyTorch Geometric, `LUOyk1999/tunedGNN`, `yandex-research/heterophilous-graphs`,
`krishnanlab/PecanPy`.

## Appendix B — Which thesis conclusions may change (checklist for 4.3)

| Thesis result | Expectation under the fair protocol |
|---|---|
| GraphSAGE best (0.878) | Direction probably holds; tuned GCN/GAT/APPNP or MLP + C&S may tie or beat it. |
| node2vec 0.839 | Probably drops somewhat once the epoch is chosen on validation; should stay well above structure-only. |
| Bag-of-words 0.766 | Likely holds; a tuned MLP may do a bit better. |
| Structural only 0.526 | Likely holds (Cora labels are topical communities, not roles). |
| Neighbour-label feature | Invalid as built; rebuilt from training labels it becomes LP / C&S and may still be strong. |
| Exact ranking among top methods | May shift across splits and seeds; call it "within noise" if error bars overlap. |
| node2vec runtime ≈ linear in \|V\| | Re-measure at fixed average degree; dense graphs inflate walk preprocessing. |
| Full-batch GraphSAGE much faster | Holds on small graphs; per-epoch cost follows \|E\|; neighbour sampling fixes per-batch cost. |

## References (from the December 2026 review)

- Shchur et al., *Pitfalls of Graph Neural Network Evaluation* (2018) — https://arxiv.org/abs/1811.05868
- Luo, Shi & Wu, *Classic GNNs are Strong Baselines* (NeurIPS 2024) — https://arxiv.org/abs/2406.08993
- Platonov et al., *A critical look at the evaluation of GNNs under heterophily* (ICLR 2023) — https://arxiv.org/abs/2302.11640
- Huang et al., *Correct and Smooth* (ICLR 2021) — https://arxiv.org/abs/2010.13993
- Grover & Leskovec, *node2vec* (KDD 2016) — https://arxiv.org/abs/1607.00653
- Hamilton, Ying & Leskovec, *GraphSAGE* (NeurIPS 2017) — https://arxiv.org/abs/1706.02216
- Ribeiro et al., *struc2vec* (KDD 2017) — https://arxiv.org/abs/1704.03165
- Donnat et al., *GraphWave* (KDD 2018) — https://arxiv.org/abs/1710.10321
- Veličković et al., *Deep Graph Infomax* (ICLR 2019) — https://arxiv.org/abs/1809.10341
- Hou et al., *GraphMAE* (KDD 2022) — https://arxiv.org/abs/2205.10803
- Liu et al., *PecanPy* (Bioinformatics 2021) — https://doi.org/10.1093/bioinformatics/btab202
- Rozemberczki et al., *PyTorch Geometric Temporal* (CIKM 2021) — https://arxiv.org/abs/2104.07788
- PyTorch Geometric releases — https://github.com/pyg-team/pytorch_geometric/releases · PyPI — https://pypi.org/project/torch-geometric/
- uv in GitHub Actions — https://docs.astral.sh/uv/guides/integration/github/
- GitHub citation files — https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/customizing-your-repository/about-citation-files
- Distill: *A Gentle Introduction to GNNs* — https://distill.pub/2021/gnn-intro/ · *Understanding Convolutions on Graphs* — https://distill.pub/2021/understanding-gnns/

---

## Session log

<!-- Claude Code adds a dated entry at the end of each work session: what changed, what was learned, what's next. -->

### 2026-12-20 — Phase 0
- **Changed:** 0.1 tools all present (Homebrew, git, gh logged in, uv 0.11, Claude Code); set
  `init.defaultBranch main`. 0.2: annotated tag `v1.0-thesis` on `1fb519d`, pushed, plus a GitHub Release with
  both PDFs. 0.3: `CLAUDE.md` committed directly to `main` (`69a0a04`); roadmap + map kept private (`docs/`
  ignored, commit `48b6ad1`).
- **Learned:** annotated vs plain tags; tags must be pushed by name; tag vs release; untracked files move with
  plain `mv`; pushed commits on `main` are permanent, so mistakes are fixed forward with a new commit, never by
  rewriting; check `git branch` before `git commit`.
- **Note:** `docs/ROADMAP.md` and `docs/THESIS_MAP.md` exist only on this MacBook: back them up by hand.
  `.git/info/` is missing in this clone (harmless; `mkdir -p .git/info` if a local exclude is ever needed).
- **Next:** 1.1 `chore/uv-packaging`, done as the first full branch → commit → push → PR → merge loop.

### 2026-12-20 — 1.1a (learning mode off from here; Claude may push and open PRs, asks before merge)
- **Changed:** PR #1 `chore/uv-packaging`: pyproject + uv.lock (Python 3.12, torch 2.12.1, PyG 2.8.1, pyg-lib
  0.7.0 from data.pyg.org), old requirements to `legacy/`, pycache untracked, CLAUDE.md Commands. Fresh-clone
  `uv sync --locked` verified.
- **Learned:** PyG `Node2Vec` rejects p, q ≠ 1 (pyg-lib only does uniform walks; no torch-cluster wheel for torch
  2.12). PecanPy breaks on NumPy 2 (via nptyping), so it's left out until 3.5/3.6.
- **Next:** merge PR #1, then 1.1b `chore/package-legacy`.

### 2026-12-20 — 1.1b, item 1.1 complete
- **Changed:** PR #2 merged (`a15cada`): `src/thesis_embeddings/` package (uv_build, editable), `train_n2v` import side
  effects removed, all notebooks `git mv`-ed to `legacy/` with only import lines rewritten, `legacy` dependency group
  (python-louvain). Fresh-clone checks: `uv sync --locked` OK, `import thesis_embeddings` OK, no pycache, 20/21
  legacy import cells run (PecanPy notebook is the known exception).
- **Learned:** `git mv` keeps history as renames; a heavily rewritten file shows as delete + add instead.
- **Next:** 1.2 `chore/config-seeds` (paths, config, seeds). The legacy notebooks still use thesis-era data paths.

### 2026-12-20 — 1.2
- **Changed:** PR #3 merged (`dce3565`): `configs/default.yaml`, `paths.py`, `config.py`, `utils.set_seed`, package
  and legacy-notebook paths made repo-relative, Windows user paths scrubbed from saved outputs, first tests (4).
- **Learned:** the roadmap's `git grep -nF 'C:\Users'` check can't see notebook JSON (backslashes are escaped there)
  or lowercase `c:`; the honest check is `git grep -iF 'c:\\users'`.
- **Next:** 1.3 legacy reproduction run (check node2vec speed first; CLAUDE.md rule 6 if > 10 min).

### 2026-12-20 — 1.3
- **Changed:** PR #4 merged (`978c404`): `legacy_protocol.py`, `results.py`, `scripts/run_legacy.py` /
  `compare_legacy.py`, thesis Table 2.1 as reference CSV, full-run results + `results/legacy_vs_thesis.md`.
- **Learned:** the thesis numbers reproduce (BoW exact; node2vec ±0.006; GraphSAGE ±0.010 but its best LR value
  isn't reached). Thesis numbers are plain accuracy; "structural only" most likely used 6 features. Squash merges
  orphan the commit hashes recorded in results → switched to merge commits.
- **Next:** 1.4 fix the neighbour-label leak (+ label propagation, Correct & Smooth).

### 2026-12-20 — 1.4
- **Changed:** PR #5 merged (`8a342a0`, merge commit): `features.train_neighbor_label_distribution`, label
  propagation + Correct & Smooth, `tests/test_no_label_leak.py` (6 tests), `results/label_leak_fix.*`.
- **Learned:** the leak-free feature scores *higher* than the thesis's leaky one (mean 0.837 vs 0.789): the thesis
  feature's real weakness was averaging class ids. LR + C&S reaches 0.904 on the 80/20 split, above the thesis
  GraphSAGE. Label methods benefit hugely from 80 % known labels; the public split will tell more.
- **Next:** 1.5 one split function for everything; select on validation.

### 2026-12-20 — 1.5
- **Changed:** PR #6 merged (`43033d0`): `splits.py`, `evaluate.py`, `models.py`, `pipeline.py`,
  `scripts/run_cora.py`; legacy node2vec loop selects on val; 20 tests.
- **Learned:** on the public split (140 labels) everything drops; graph-aware models hold up best. The old
  training loop's `plt.show()` blocks scripts (set `MPLBACKEND=Agg` when calling legacy code from the terminal).
- **Next:** 1.6 multi-seed results with mean ± std.

### 2026-12-20 — 1.6 (Phase 1 complete)
- **Changed:** PR #7 merged (`afa00e2`): `summary.py`, `run_cora.py` writes `results/cora_runs.csv` (1,240 rows) and
  `cora_summary.csv/.md`; full run 10 seeds × 2 schemes at `312ab13`, ~70 min.
- **Learned:** public split (140 labels): supervised GraphSAGE 0.790 ± 0.006, unsup GraphSAGE+LR 0.775, C&S 0.782,
  node2vec+LR 0.713, BoW+LR 0.576. Random 60/20/20: C&S 0.886 ± 0.009 ≈ sup GraphSAGE 0.881 ± 0.018. node2vec's
  val-chosen epoch is often 40/40 → more epochs may help (3.2).
- **Next:** Phase 2 — 2.1 one evaluation function.

### 2026-12-20 — 2.1 + determinism fix
- **Changed:** PR #8 (`0b84d7b`): `evaluate.evaluate_embeddings` is the only classifier loop; legacy protocol
  delegates to it (exact: 84/84 tabular, 34/34 label-leak values identical). PR #9 (`25fe6b7`): scripts default to
  1 torch thread; `tests/test_determinism.py`.
- **Learned:** with 4 CPU threads, full-batch GraphSAGE isn't bit-reproducible (same seed → embeddings differ by up
  to 0.47); 1 thread is deterministic and no slower here. Committed GraphSAGE rows (1.3, 1.6) were made with 4
  threads: valid, but a re-run will differ slightly.
- **Next:** 2.2 scripts for runs, notebooks for stories. Open question for the user: re-run 1.6 (~70 min) at 1 thread
  so the committed GraphSAGE numbers are bit-reproducible?

### 2026-12-20 — 2.2
- **Changed:** PR #10 merged (`65cfaae`): `run_cora.py --config` (schemes + node2vec epochs in the YAML),
  `notebooks/01_cora_results.ipynb` (results-only, executed with outputs), README quick start, nbformat/nbclient.
- **Learned:** README quick start verified in a fresh clone (8.4 min). Across thread settings, sklearn's MLP can
  differ by a node or two; within one setting runs repeat exactly.
- **Next:** 2.3 tests and CI.

### 2026-12-20 — 2.3
- **Changed:** PR #11 merged (`0e714dc`): smoke tests (2-epoch shapes, whole pipeline on Karate Club), node2vec q
  test (xfail while PyG refuses q != 1), C&S fix for classes without training nodes, CI workflow + README badge.
- **Learned:** CI is green on main (badge "passing", ~40 s per run). Throwaway draft PR #12 with `assert 1 + 1 == 3`
  went red, then was closed. setup-uv only has full-version tags (`@v10` failed to resolve).
- **Next:** 2.4 README, licence, citation. First the 1-thread re-run of the Cora table (user decision).

### 2026-12-20 — 2.4 (Phase 2 complete except the release)
- **Changed:** 10-seed Cora re-run on 1 thread at `0e714dc` (~77 min). PR #13 (`d562491`): new README (table
  generated from `results/cora_summary.csv` by `scripts/update_readme.py`, guarded by a test), LICENSE, CITATION.cff,
  headline figure, version 1.1.0. PR #14 (`5a2bf90`): plain-MIT LICENSE so GitHub detects it.
- **Learned:** 1-thread vs 4-thread: all values identical except unsupervised GraphSAGE (≤ 0.037) and 9 node2vec
  GB/MLP values (≤ 0.0055); headline table unchanged at 3 decimals. GitHub's licence detection fails if LICENSE has
  extra text appended. "Cite this repository" appears as soon as a valid CITATION.cff is on main.
- **Next:** publish release v1.1.0 (needs the user's OK), then Phase 3 (3.1).

### 2026-12-21 — 3.1
- **Changed:** PR #15 merged: `models.train_supervised` (one loop/budget for every supervised model), MLP, SGC, GCN,
  GAT, APPNP at paper defaults, untuned; 10 seeds × 2 splits (~4 min); README table + TL;DR + figure updated.
- **Learned:** on the public split every classic GNN beats the thesis's supervised GraphSAGE by > 1 std (APPNP
  best); on the random split the top five are within 1 std. MLP ≈ BoW + LR. A pipe through `tail` hides pytest's exit
  code: use `set -o pipefail`.
- **Next:** 3.2 fair, light tuning (same budget per model; node2vec p/q blocked on biased walks: decide PecanPy /
  own walker). Release v1.1.0 still awaiting an explicit OK.

### 2026-12-21 — release v1.1.0, 3.2 part 1
- **Changed:** release v1.1.0 published. PR #16: tunable models, `scripts/tune.py` (30 Optuna trials per model and
  split, validation only), tuned configs in `configs/tuned/`, 10-seed tuned results, README tuned-vs-default table,
  own biased node2vec walker (`walks.py`).
- **Learned:** an equal tuning budget barely moves test accuracy for the graph models (< 1 std; validation gains
  were overfitting one val set). Measuring before running pays off: 20 walks/node would have made node2vec ~4× slower.
- **Next:** node2vec tuning (option A, running), its 10-seed evaluation (~70 min), PR for 3.2 part 2.

### 2026-12-21 — 3.2 complete (node2vec)
- **Changed:** PR #17 merged: tuned node2vec config (option A, one setting for both splits; 48 min), 10-seed
  evaluation (~75 min), README row + TL;DR.
- **Learned:** tuned node2vec (p = q = 0.25, lr 0.098) is within noise of the default on test. My tuning capped
  trials at 20 epochs while evaluation uses 40; at 40 epochs the default already matches the tuned validation
  accuracy, so the "gain" was faster training. Lesson: tune and evaluate with the same epoch budget.
- **Next:** 3.3 faithful GraphSAGE embeddings (random-walk co-occurrence loss, as in the paper).

### 2026-12-21 — 3.3
- **Changed:** PR #18 merged: paper-faithful unsupervised GraphSAGE loss (random-walk positives, degree^0.75
  negatives), full-batch and NeighborLoader [25, 10]; 10 seeds × 2 splits (~6 min); README/figure updated.
- **Learned:** all three variants within 1 std: the thesis's 1-hop simplification cost nothing. Seed-0 validation
  suggested otherwise (third single-seed fluke today). `set -o pipefail` caught a commit with failing README tests
  before it happened; I committed the model code first and the README labels after the run.
- **Next:** 3.4 redo the runtime study (needs a timing-protocol plan and a laptop-time estimate first).

### 2026-12-22 — 3.4
- **Changed:** PR #19 merged: `scaling.py`, `scripts/run_scaling.py`, results/runtime*.csv/.md (~55 min run),
  notebook 02 + figure, README runtime section.
- **Learned:** at fixed degree node2vec (1.03) and full-batch GraphSAGE (1.07) are linear in |V|; node2vec is flat in
  |E|; under the thesis's fixed p, GraphSAGE goes ~n^1.86 (|E| ~ n²) while node2vec's linearity was genuine.
  Measuring with the real data loader matters (pre-materialised walks doubled skip-gram time).
- **Next:** 3.5 PecanPy comparison (needs the PecanPy/NumPy-2 decision: separate environment).

### 2026-12-22 — 3.5
- **Changed:** PR #20 merged: `envs/pecanpy` (separate uv project, numpy<2), `scripts/pecanpy_embed.py`,
  `scripts/run_pecanpy.py`, results/pecanpy_*.csv/.md, PecanPy rows in cora_runs.csv, README section.
- **Learned:** per epoch PecanPy ≈ PyG (slightly faster); PecanPy's single Word2Vec epoch matches our 40-epoch
  node2vec on Cora, and ours picked its last epoch in 13/20 runs (under-trained). macOS Low Power Mode roughly halves
  single-thread speed: timing rows now record the power state.
- **Next:** 3.6 BFS vs DFS 2×2. Consider more node2vec epochs / higher lr there (validation-selected).

### 2026-12-22 — 3.6
- **Changed:** PR #21 merged: `synthetic.py` (SBM, shapes-on-cycle, barbells), `structural.py` (features,
  GraphWave), `walks.node2vec_gensim`, `scripts/run_bfs_dfs.py`, notebook 03 + two figures, README answer.
- **Learned:** labels following proximity vs position decide; q barely matters (within 1 std everywhere). node2vec
  fails on role labels at every q; GraphWave/structural features succeed. Balanced accuracy is the right metric for
  unbalanced role labels.
- **Next:** 3.7 heterophily check (SBM with homophily below 1/k is a natural extension of these generators).

### 2026-12-22 — 3.7
- **Changed:** PR #22 merged: `make_splits` handles several fixed splits (seed % k), `scripts/run_heterophily.py`,
  results/heterophily_*.csv/.md, README "Beyond Cora".
- **Learned:** supervised GraphSAGE > node2vec on all three graphs; unsupervised GraphSAGE > node2vec except on
  amazon-ratings (all near majority). On roman-empire GCN < MLP: mixing self and neighbour features hurts under
  heterophily; GraphSAGE's separate root weight doesn't.
- **Next:** 3.8 DGI baseline.

### 2026-12-22 — 3.8
- **Changed:** PR #23 merged: `models.dgi_snapshots` (paper setup), DGI in METHODS/HEADLINE, 10 seeds × 2 splits,
  README table + TL;DR bullet + figure.
- **Learned:** DGI is the best embedding method (public 0.822, on par with supervised GNNs; random 0.866, below
  them). Reproduces the paper's Cora number under the fair protocol.
- **Next:** 3.9 property map (M–L).

### 2026-12-22 — 3.9
- **Changed:** PR #24 merged: `synthetic.property_graph` + `graph_properties`, `scripts/run_property_map.py`,
  results/property_map*.csv/.md, notebook 04 + 2 figures, README section.
- **Learned:** homophily is the biggest lever; GNNs need informative features (uninformative features make GCN worse
  than structure-only methods); degree spread hurts edge-only methods; clustering effect confounded with a homophily
  drift (reported as inconclusive). Calibrating the base (MLP ≈ 0.65) mattered: the first base had a ceiling.
- **Next:** 3.10 structure + text (concatenate embeddings with features).

### 2026-12-22 — 3.10 (Phase 3 complete)
- **Changed:** PR #25 merged: `pipeline.CONCAT` (BoW ‖ node2vec via LR/MLP/GCN, BoW ‖ DGI), 10 seeds × 2 splits,
  README table/TL;DR/figure.
- **Learned:** concatenation beats BoW alone, beats node2vec only with many labels (+1 std random; −3 std public:
  1,433 word dims swamp 128); GCN and DGI gain nothing. The roadmap's "likely positive answer" was mostly wrong.
- **Next:** Phase 4. 4.1 export site data can run autonomously; 4.2 needs approval to enable GitHub Pages; 4.3
  needs a decision on where a public write-up lives (docs/ is git-ignored).

### 2026-12-22 — 4.1
- **Changed:** PR #26 merged: `scripts/export_site_data.py`, `site/data/` (Cora points with UMAP/t-SNE for 4
  embeddings, all results tables as JSON, projector TSVs), `tests/test_site_data.py`, umap-learn in a `site` group.
- **Learned:** `.gitignore`'s `data/` matched `site/data` too; anchored to `/data/`. Check `git status` output
  before trusting a commit message.
- **Next:** 4.2 site: build it on a branch; **enabling GitHub Pages needs the user's OK**. 4.3: decide where a
  public write-up lives (docs/ is git-ignored).

### 2026-12-22 — 4.2 (built, not deployed)
- **Changed:** PR #27 merged: `site/` (index.html, app.js, style.css; Plotly 3.7.0 CDN; reads only site/data),
  karate.json export, `.github/workflows/pages.yml` (manual trigger only).
- **Learned:** render-test static pages in headless Chrome (`--headless=new --screenshot`): it caught a WebGL-only
  scatter and plotly.js's non-single-hue "Blues".
- **Waiting on the user:** (1) OK to enable GitHub Pages (`gh api -X POST repos/csabajozsef/thesis_coding/pages -f
  build_type=workflow`), then switch on the push trigger and link the site from the README; (2) 4.3: where should a
  public write-up live, given docs/ is git-ignored (e.g. `report/report.md`, or un-ignore one docs file)?

### 2026-12-22 — 4.2 live
- **Changed:** user approved; Pages enabled (source: GitHub Actions); PR #28 merged (push trigger, README badge +
  link). Deploy run green; live page renders all charts (checked headless).
- **Next:** 4.3 write-up, **kept private** (user, 2026-12-22): `docs/report.md`, not committed.

### 2026-12-22 — 4.3 (private)
- **Changed:** `docs/report.md` written (summary, method changes, legacy reproduction, fair-protocol table, Appendix B
  checklist with verdicts, answers to the open questions, runtime, limitations, changelog). Private by the user's
  choice; nothing committed.
- **Next:** roadmap phases 0–4 are done. Remaining ideas are in the parking lot (time-series graphs, graph
  classification). Back up docs/ (git-ignored, not on GitHub).

### 2026-12-22 — docs/ made public
- **Changed:** `docs/` un-ignored; ROADMAP, DECISIONS, THESIS_MAP and report.md committed (branch `docs/public-docs`);
  README links them. This also gives these files a backup on GitHub.
- **Status:** every roadmap item is done except optional 0.4 (roadmap → GitHub issues). Parking lot: time-series
  graphs, graph classification, LSTM aggregator, `torch.compile`, LLM node features.

### 2026-12-28 — roadmap closed, release v1.2.0
- **Changed:** 0.4 closed as won't do; version 1.2.0 in `CITATION.cff`, `pyproject.toml` and `uv.lock` (branch
  `chore/release-1.2.0`); release v1.2.0 covers everything merged since v1.1.0 (3.2–3.10, Phase 4, public docs).
- **Learned:** the version lives in three files; `uv lock` updates the lock after `pyproject.toml` changes.
- **Next:** nothing left on the roadmap. Parking-lot ideas are follow-up projects (first candidate: time-series
  graphs).
