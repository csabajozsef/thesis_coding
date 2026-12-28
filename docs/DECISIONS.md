# Decision & update log

Every decision Claude Code makes on its own, and every change it pushes or merges, gets a dated entry here.
Newest at the bottom. Kept private until 2026-12-22, then published with the rest of `docs/`.

Format: **D** = decision (what, why, alternatives considered), **U** = update (what changed, where, PR/commit).

---

## 2026-12-20

- **D: Repo working mode.** Learning mode off. Claude may branch, commit, push, open and merge PRs itself, and logs
  everything here. Still asks before: releases, GitHub Pages, deleting tracked files, anything in the hard rules.
  *(user decision)*
- **D: Keep `docs/` private.** `docs/ROADMAP.md`, `docs/THESIS_MAP.md` (and this file) stay git-ignored; `CLAUDE.md`
  is public on `main`. Revisit before item 4.3 (public `docs/report.md`). *(user decision)*
- **U: 0.2.** Annotated tag `v1.0-thesis` on `1fb519d` + GitHub Release with both PDFs. *(user)*
- **D: Split item 1.1** into 1.1a (environment) and 1.1b (package + legacy move). Why: two unrelated jobs; smaller
  PRs are easier to review.
- **D: Pin torch 2.12.1 / PyG 2.8.1 / pyg-lib 0.7.0, Python 3.12.** Why: PyG 2.8 supports torch 2.9–2.12; pyg-lib
  has macOS arm64 cp312 wheels only for torch 2.12 (none for 2.13–2.15). Alternative rejected: newest torch 2.16 —
  no PyG support.
- **D: Lock for macOS arm64 + Linux x86_64 only; CPU torch on Linux.** Why: those are the only machines (laptop,
  CI); avoids resolving Windows and pulling GBs of CUDA wheels in CI.
- **D: Leave PecanPy out; keep NumPy 2.** Why: PecanPy → nptyping uses `np.bool8` (removed in NumPy 2). Alternative:
  constrain NumPy < 2 (resolves, but pins NumPy 1.26 from 2024 and older pandas/scipy). Nothing needs PecanPy before
  3.5/3.6. Revisit there.
- **Finding: PyG `Node2Vec` rejects p, q ≠ 1** (`Uniform sampling required for now`); torch-cluster has no wheel for
  torch 2.12. So biased walks need PecanPy or a hand-written walker. Recorded in `CLAUDE.md`.
- **D: Keep the old `requirements.txt`** as `legacy/requirements-thesis-windows.txt` (unchanged) instead of
  deleting it. Why: record of the thesis environment.
- **U: PR #1 merged** (squash, `070fb0d`): pyproject + uv.lock, legacy requirements, pycache untracked, `.gitignore`,
  CLAUDE.md Commands/tech notes, README setup. Verified: fresh clone `uv sync --locked` OK.
- **D: Merge style = squash merge.** Why: one Conventional-Commits commit per roadmap item on `main`; no history
  rewriting of `main` involved.
- **D: Keep the original module names** (`utils`, `training`, `graph_creation`, `graph_vis`, `train_n2v`) inside
  `thesis_embeddings` for now. Why: 1.1 is about making things import; renaming to data/splits/models/evaluate/walks
  belongs to the refactor items (1.5, 2.1) where the code changes anyway.
- **D: `train_n2v` side effects:** seeds/device and the p/q grid now default to `None` and are created on call. The
  two duplicate functions now share one helper, differing only in save path (as before). Behaviour unchanged.
- **D: Unused legacy imports** (`torch_cluster`, `torchsummary`, `ogb`) are commented out with a `[legacy fix]` note,
  not installed. Why: never used beyond the import line; `torch_cluster` has no wheel for torch 2.12 anyway.
- **D: `legacy` dependency group** with `python-louvain` (actually used in `bfs_dfs_graph creation.ipynb`), installed
  by default via `default-groups = ["dev", "legacy"]`.
- **D: `time_pecanpy.ipynb` stays a documented exception** to "every legacy import cell runs": a note was added to
  the cell; PecanPy is decided at 3.5.
- **D: Build backend `uv_build`** (uv's own; supports the `src/` layout with no extra config).
- **U: PR #2 merged** (squash, `a15cada`). Roadmap item 1.1 ticked.
- **D: Seeds in config = 0–9 (quick: 0–2), `legacy_seed: 42`.** Why: CLAUDE.md asks for ≥ 10 seeds; 42 kept only for
  the thesis reproduction (1.3).
- **D: Repo root found from the package file** (walk up to `pyproject.toml`) rather than from cwd or an env var. Why:
  works from any folder with the editable install; no setup.
- **D: Planetoid root = `data/`** (files in `data/Cora/raw|processed`) instead of the thesis's doubled
  `training_data/datasets/Cora/Cora/…`.
- **D: `train_node2vec` became an alias of `train_node2vecs`.** Why: they only differed in `../` vs `./` save paths,
  which are now the same repo-relative folder.
- **D: Scrubbed Windows user-folder prefixes in saved notebook outputs** (warnings/tracebacks/reprs) with
  placeholders. Why: roadmap acceptance (`C:\Users` gone) and it removes the Windows username from public files.
  Messages and results untouched. Old "Best model state saved to '../training_data/…'" prints left as historical
  record. `time_pecanpy.ipynb`'s `graph_*.edg` inputs left relative to the notebook (tracked files next to it).
- **D: Added 4 small tests now** (paths/config/seed) rather than waiting for 2.3. Cheap and they guard the helpers.
- **U: PR #3 merged** (squash, `dce3565`). Roadmap 1.2 ticked. (gh's post-merge fast-forward warning was harmless:
  local main was just behind; fixed with `git pull --ff-only`.)
- **D (1.3): node2vec reproduced with p = q = 1, 40 epochs, final-epoch embeddings.** Why: thesis appendix says
  p = q = 1 (the saved notebook run used q = 2); PyG no longer supports q ≠ 1 anyway. The notebook's "best test epoch"
  checkpoint was never loaded back, so final-epoch embeddings are faithful. GraphSAGE: 99 epochs (`range(1, 100)`).
- **D (1.3): reproduced all Table 2.1 columns**, not just the three named in the roadmap (BoW, node2vec, GraphSAGE):
  the tabular ones are cheap and make the comparison complete. The leaky column is labelled `…_LEAKY`.
- **D (1.3): reseed with 42 before each method and before the classifier loop.** Why: the notebooks relied on the
  global NumPy seed for unseeded classifiers; bit-exact RNG state can't be recreated, deterministic reseeding can.
- **D (1.3): record both accuracy and balanced accuracy.** The thesis caption ("averaged over categories") is
  ambiguous. Quick run settled it: BoW matches 6/6 to 4 decimals with **plain accuracy**, balanced is ~0.05 off.
- **Finding (1.3): thesis "structural only" column ≈ 6 features** (+ betweenness + closeness; off-by-default flags in
  `add_new_features`). Mean abs. diff 0.045 → 0.003 (quick run). Added as variants `structural_6`,
  `bow_structural_6` rather than replacing the 4-feature version (notebook default).
- **D (1.3): thesis Table 2.1 stored as `results/reference/thesis_table_2_1.csv`, transcribed from PDF page 30**
  with provenance in the file header. It's a quoted source, not a computed result (CLAUDE.md rule 7 spirit).
- **D (1.3): `--quick` results go to `results/*_quick.*`, git-ignored.** Only full runs are committed.
- **D (1.3): new `results.py` row schema**: run_id, method, classifier, dataset, split_scheme, seed, metric, value,
  runtime_s, params (JSON), git_commit (`-dirty` if uncommitted changes). Reused by later items.
- **Timing (1.3):** node2vec ≈ 25 s/epoch on this MacBook (4 threads) → full run ≈ 20–25 min. Asked user before the
  full run (CLAUDE.md rule 6).
- **U: PR #4 merged** (squash, `978c404`). Full legacy run at `efc76b2` took ~8 min (node2vec ~10 s/epoch, not the
  25 s measured earlier). Results: BoW 6/6 exact; leaky column 5/6; node2vec mean |Δ| 0.006; GraphSAGE 0.010
  (LR 0.8524 vs thesis 0.8782); structural 6-feature variant 0.003 vs 0.045 for the notebook default.
- **D: Switch merge style to merge commits (`gh pr merge --merge`) from now on** (reverses the squash decision).
  Why: result rows record the commit they were produced at; squash merging leaves those commits off `main`
  (`efc76b2` is reachable only via GitHub's `refs/pull/4/head`). Merge commits keep them in `main`'s history.
- **D (1.4): fixed feature = normalised class distribution of training neighbours** (rows of nodes without training
  neighbours stay all-zero). Evaluated on the thesis 80/20 split so it compares 1:1 with the leaky column.
- **D (1.4): fixed hyperparameters, not tuned:** LP 50 layers α 0.9; C&S correction 50/1.0, smoothing 50/0.8,
  autoscale, base = sklearn LogisticRegression on BoW. Tuning on validation is 3.2.
- **D (1.4): leak test on Karate Club** (ships with PyG, no download) scrambling every non-training label; plus a
  sanity test that the old feature *does* change, and that masks equal the classifier's split.
- **D (1.4): no `tabulate` dependency**; markdown tables are written by a small helper.
- **Finding (1.4):** fixed feature beats the leaky one (mean over 7 classifiers 0.8366 vs 0.7891); LP 0.8542;
  LR + C&S 0.9041 (single seed). Not treated as "major" (no blocker), reported in PR #5.
- **U: PR #5 merged** with a merge commit (`8a342a0`); result commit `f738ddb` is on main.
- **D (1.5): unsupervised embeddings selected by snapshot** (node2vec every 5 epochs, GraphSAGE every 3) using LR
  validation accuracy; trained once per seed and reused for both split schemes (halves the node2vec cost).
- **D (1.5): supervised GraphSAGE added** to the pipeline (thesis appendix architecture, wd 5e-4, patience 50) as the
  "GNNs early-stop on val" part of the item; GCN/GAT/etc. stay in 3.1.
- **D (1.5): public split coverage** — the done-when "masks cover all nodes" only holds for random_60_20_20; Planetoid
  public leaves 1,068 nodes unused by design. Tests reflect that.
- **D (1.5): legacy notebooks' own training loops left as they are** (history); the shared `training.model_training_n2v`
  they call now selects on val. "No selection on test_mask" is checked for `src/` and `scripts/`.
- **D (1.5): sklearn classifiers now seeded** (`random_state=seed`) in the fair-protocol evaluator.
- **Bug fixed (1.5):** `best_epoch` was reset inside the epoch loop in `model_training_n2v`.
- **Incident (1.5):** my smoke test of the legacy loop hung on its `plt.show()` for 10 min; stopped the process I
  started. No effect on the repo.
- **U: PR #6 merged** (merge commit `43033d0`).
- **D (1.6): summary keeps the latest row per (method, classifier, scheme, seed, metric)**, so re-running a seed
  replaces it; sample std (ddof = 1).
- **D (1.6): headline tables show one pre-chosen classifier (logistic regression) per embedding method**, not the
  best-by-test classifier (that would be selection on test). All classifiers stay in `cora_summary.md`.
- **Finding (1.6):** node2vec's validation-selected epoch is at the cap (40) in most random-split runs → under-trained
  at the thesis's 40 epochs; revisit in 3.2.
- **Correction (1.6):** PR #7 text first said "1,820 rows"; the file has 1,240. Fixed the PR description
  (my arithmetic error, not from a file — exactly what CLAUDE.md rule 7 guards against).
- **U: PR #7 merged** (merge commit `afa00e2`). Phase 1 done.
- **D (2.1): one function `evaluate.evaluate_embeddings`** accepting masks or ordered index arrays; `legacy=True`
  gives the notebooks' classifier settings. Keeping the train_test_split row order keeps the legacy reproduction
  exact (RF bootstrap / MLP are order-sensitive).
- **D (2.1): legacy notebooks keep their own classifier loops** (CLAUDE.md protects them); the "no own loop" rule is
  applied to `src/`, `scripts/` and future `notebooks/`.
- **U: PR #8 merged** (`0b84d7b`). Verified 84/84 legacy tabular and 34/34 label-leak values identical.
- **Finding → fix:** GraphSAGE full-batch training is non-deterministic with 4 torch threads (scatter-add order);
  deterministic with 1. node2vec deterministic either way, 1 thread not slower. **D: scripts default to
  `--threads 1`** (separate PR #9, not a roadmap item; merged `25fe6b7`). Did **not** re-run 1.3/1.6 on my own
  (70 min of laptop time; results remain valid) — asked the user.
- **D: re-run the 10-seed Cora experiment at 1 thread before item 2.4** (README results table), not now.
  *(user decision, 2026-12-20)*
- **D (2.2): config holds `split_schemes` (list) and a `cora:` section** (node2vec epochs, quick epochs); the unused
  single `split_scheme` key was replaced.
- **D (2.2): story notebook is executed headlessly with nbclient and committed with outputs** (GitHub renders it).
  Chart labels read `cora_summary.csv` (not recomputed) so chart and table can't disagree; shared x-scale across
  split panels; dataviz palette slots 1–2 validated on white (orange contrast WARN → direct labels).
- **D (2.2): headline README results table deferred to 2.4** (after the 1-thread re-run); 2.2 adds only a quick start.
- **Finding (2.2):** fresh-clone vs earlier run: all deterministic methods identical; one MLP val value differs by
  2 nodes across thread settings (sklearn BLAS); unsup GraphSAGE differs (4-thread issue, fixed in #9).
- **U: PR #10 merged** (`65cfaae`).
- **D (2.3): node2vec q test is an xfail, not a skip**: it runs the real check automatically if PyG gains support,
  and its reason text documents why it is expected to fail today.
- **Fix (2.3): `correct_and_smooth` column placement**: predict_proba columns now follow `base.classes_`.
  Committed Cora results unaffected (every class has training nodes in both split schemes).
- **D (2.3): CI = one Linux job** (`uv sync --locked`, `uv run pytest`) on PRs and pushes to main; actions pinned
  (`checkout@v7`, `setup-uv@v10.4.2`; setup-uv has no moving major tag); read-only token; 20-min timeout.
- **U: red-check** via throwaway draft PR #12 (failing test → CI red), closed unmerged, branch deleted.
- **U: PR #11 merged** (`0e714dc`); CI on main green, badge "passing".
- **U: 10-seed Cora re-run at 1 thread** (`0e714dc`, run 20261220T210121Z). Old 4-thread rows kept in
  `cora_runs.csv` as history; summary uses the latest run per seed.
- **D (2.4): README table is generated, never typed** (`scripts/update_readme.py` between markers;
  `tests/test_readme_results.py` fails on drift). `summary.HEADLINE` = the one method→classifier mapping (LR fixed in
  advance), shared by README and notebook.
- **D (2.4): TL;DR wording checked against the numbers**: C&S ties supervised GraphSAGE only on the random split
  (public: close second); the training-neighbour-label feature helps with many labels, barely with 140.
- **D (2.4): author name in LICENSE/CITATION.cff as on the thesis title page** (Csaba József, Western order); no
  email or other personal details. Supervisor written as Dr. András Lukács (Western order) in the README.
- **D (2.4): figures for the README live in `results/figures/`** (`plots/` and `docs/` are git-ignored); the
  notebook writes them.
- **Fix: notebook curve cell kept the first run per seed** → now the latest (caught before merge).
- **U: PR #13 merged** (`d562491`). **Fix → PR #14** (`5a2bf90`): LICENSE plain MIT (appended CC BY note blocked
  GitHub's detection: NOASSERTION → MIT). Thesis-PDF licence stated in the README.
- **Pending (needs user):** publish release `v1.1.0` (CLAUDE.md rule 4).
- **D (release): "continue" (2026-12-21) not taken as approval to publish v1.1.0**: rule 4 needs an explicit yes;
  kept pending and moved on to 3.1.
- **D (3.1): one supervised training loop** (200 epochs, patience 50, early stop on val) for all end-to-end models;
  paper-default hyperparameters, untuned until 3.2. GraphSAGE refactor verified bit-identical (2 seeds × 2 splits).
- **D (3.1): raw binary BoW features for every model** (no row normalisation, unlike the GCN/GAT papers), so all
  methods see the same input; normalisation can be a 3.2 tuning option.
- **D (3.1): README TL;DR rewritten** for the new finding (classic GNNs > supervised GraphSAGE on public split).
- **Incident (3.1):** `8f653d3` committed with 2 failing README tests (expected before the run, but hidden by a pipe
  through `tail`). Fixed in the next commit; noted in PR #15; pytest now run under `pipefail`.
- **U: PR #15 merged.**
- **U: release v1.1.0 published** (2026-12-21, user: "you can publish it") on main `2ecd1d4` (includes 3.1),
  marked Latest; notes qualitative + links to results (no hand-typed numbers). `v1.0-thesis` untouched.
- **D (3.2, user "yes and yes"): own biased walker** (`walks.py`, rejection sampling in torch, plugged into PyG
  Node2Vec; PyG sampler kept at p = q = 1 → default bit-identical) and **30 trials per model**.
- **D (3.2): Optuna TPE, seed 0, trial 0 = paper default, validation only**; shared lr / weight-decay /
  normalisation ranges, per-model architecture ranges; tuning uses the seed-0 masks, evaluation all 10 seeds.
- **D (3.2): node2vec walks per node capped at 10** (default) so no trial costs more than the thesis setting
  (20 walks/node measured ~3.7× slower per epoch).
- **D (3.2, user "yes"): node2vec option A**: one config for both splits (it never sees labels), objective = mean
  val accuracy over the splits, 30 trials × max 20 epochs; evaluation trains once per seed for both splits.
- **Finding (3.2):** tuning moved every graph model's test accuracy by < 1 std (val gains were overfitting the one
  tuning val set); only MLP gains clearly (public). Ranking unchanged. README TL;DR updated.
- **Incident:** my first node2vec `--quick` dry run used the full 20-epoch budget (~10 min, competing with the tuning
  run); I stopped my own process and added `quick_node2vec_epochs: 2`.
- **U: PR #16 merged** (3.2 part 1).
- **Finding + own flaw (3.2 node2vec):** tuning trials capped at 20 epochs (incl. the default) vs 40 in evaluation
  inflated the apparent tuning gain (default at 40 epochs ≈ tuned on validation). **D: not re-run** (matched-budget
  evidence already shows no gain; ~2.5 h laptop time); caveat written into README and PR #17.
- **U: PR #17 merged; 3.2 done.**
- **D (3.3): only the loss differs between variants** (same encoder, optimiser, 99 epochs, 5 negatives); walk pairs
  from fresh length-5 walks each epoch (one per node, ≈ #edges pairs); negatives ∝ degree^0.75 as in the paper.
- **D (3.3): sampled variant 30 epochs, snapshot every epoch** (~27 updates/epoch; at 99 epochs it plateaued by
  epoch ~3 and took 55 s/seed). Snapshots on the full graph for all variants.
- **Finding (3.3):** three variants within 1 std on both splits.
- **Process:** model code committed at `b029dbd` with the README-label change stashed so the run's commit passes
  all tests; labels + README regenerated after the run. **U: PR #18 merged.**
- **Standing (user, 2026-12-22): "for the plan you dont have to ask, just do it"**: Claude picks designs/budgets,
  states the estimate, logs here. Memory updated.
- **D (3.4): option B budget** (node2vec ≤ 3·10⁴ nodes, GNNs to 10⁵); networkx fast_gnp generator (PyG's ER is O(n²)
  memory); density sweep at n = 3000 to keep node2vec cheap; slopes fitted on n ≥ 1000 for fixed degree.
- **D (3.4): skip-gram time = loader epoch − walks-only pass** (first design pre-materialised walks, ~1 GB at 1e4,
  inflating skip-gram ~2×; discarded, numbers not committed).
- **Finding (3.4):** roadmap expectation "old result tracked |E|, not |V|" holds for GraphSAGE (n^1.86 under fixed p)
  but not node2vec (cost independent of |E|; linear in |V| genuinely). Written precisely in README/PR.
- **Incident:** full run's summary step crashed on a label bug after data was written; fixed + re-summarised +
  regression test. **U: PR #19 merged.**
- **D (3.5): PecanPy in a separate uv project `envs/pecanpy`** (numpy<2), called as a subprocess; resolves the
  CLAUDE.md open question. Main env stays NumPy 2.
- **D (3.5): like-for-like timing** = each tool's real one-epoch pipeline (PecanPy preprocess+walks+Word2Vec; ours
  loader epoch incl. walks); ER at n = 3000 (not 1e4) to keep the run < 1 h in Low Power Mode.
- **D (3.5): PecanPy accuracy uses its reference setup (1 Word2Vec epoch)**, not tuned; evaluated with the same
  fair-protocol classifiers, appended to cora_runs.csv as node2vec_pecanpy_<mode>.
- **Finding:** Low Power Mode (battery) ≈ 2× slower; 3.4 absolute seconds likely affected (slopes not). README
  caveat added; `utils.power_state()` recorded in timing rows from now on.
- **Finding:** our node2vec selected its last epoch in 13/20 runs → under-trained at 40 epochs. Not changed yet.
- **Incidents:** first full run crashed on a stale phase name in a print (I skipped re-running --quick after a
  rename; ~8 min lost); gensim "Exception ignored in our_dot_float" messages judged harmless (finite embeddings,
  accuracy in line). Rows tagged `ab81a04-dirty` (docs-only uncommitted changes). **U: PR #20 merged.**
- **D (3.6): gensim in the main env** (4.4 supports NumPy 2); node2vec for 3.6 = own walker + gensim, fixed setup
  (window 10, length 80, 5 epochs, dim 64), no tuning; ~26 min for 10 seeds vs hours with PyG's 40 epochs.
- **D (3.6): struc2vec skipped** (no NumPy-2 package; port too large); GraphWave implemented from the paper (exact
  eigh) + hand-made structural features as role baselines.
- **D (3.6): headline metric balanced accuracy** (role labels unbalanced); features standardised on train nodes.
- **Correction:** gensim's "Exception ignored ... our_dot_float" is gensim's own (appears without PecanPy); PR #20's
  guess was wrong; harmless (accuracies sane). Noted in CLAUDE.md.
- **U: PR #21 merged.**
- **D (3.7): Cora default settings, no tuning** on roman-empire/amazon-ratings (question = do conclusions transfer
  as-is); node2vec via gensim 1 epoch (3.5 evidence); datasets' fixed splits via make_splits 'public' (seed % 10).
- **Habit (after 2 crashes from post-check edits, #20 and #22): smoke-run the cheapest config after every edit to a
  run script, before the full run.**
- **U: PR #22 merged.**
- **D (3.8): DGI epoch chosen on validation** (snapshots every 10 of 300 epochs) instead of the paper's
  training-loss early stopping, to match the other embeddings. GraphMAE skipped (optional).
- **Incident (3.8):** commit 704a2f3 red (README-table tests) — HEADLINE listed DGI before its rows existed and the
  commit was chained with `;` after pytest. **Habit: gate every `git commit` with `&&` on a pytest pipe with
  pipefail.** Branch head green; noted in PR #23. **U: PR #23 merged.**
- **D (3.9): own degree-corrected SBM generator** with Gaussian class features; triangle closure made
  homophily-preserving (first version dropped homophily 0.70→0.49); residual drift (→0.62) reported, clustering
  conclusion marked inconclusive. Base feature signal calibrated to MLP ≈ 0.65 (signal 1.0 gave a ~0.95 ceiling).
  Role method = structural features (GraphWave's char. function is O(n²·t) memory at n = 1000). Random 60/20/20, 5
  seeds as in the roadmap. **U: PR #24 merged.**
- **D (3.10): blocks standardised per feature on train nodes, no per-block reweighting** (as the roadmap specified);
  embeddings at their own validation-selected epoch; HEADLINE labels held back until results existed (all commits
  green). Run ~2.5 h on battery (Low Power Mode). **U: PR #25 merged. Phase 3 complete.**
- **D (4.1): one seed (0), public split** for the explorer; classes shown as "class 0–6" (Planetoid has no names; not
  guessed); umap-learn in a `site` dependency group (default-installed; adds numba/llvmlite/pynndescent only).
- **Incident (4.1):** `.gitignore` `data/` matched `site/data`; a commit claimed to add the data but didn't (CI
  skipped the site tests). Fixed (`/data/`), PR comment added. **U: PR #26 merged.**
- **D (4.2): static site, Plotly 3.7.0 (newest 3.x; 4.x is a fresh major), Okabe–Ito method colours, explicit
  single-hue heat-map ramp, SVG scatter (no WebGL dependency). Pages workflow merged with a manual trigger only.**
  **U: PR #27 merged.** **Stopped here:** enabling Pages and the 4.3 docs location need the user (hard rule 4 /
  earlier note to raise the docs/ conflict before 4.3).
- **U (2026-12-22): "yes and keep it private for now"** — enable GitHub Pages and publish; the 4.3 write-up stays
  private (docs/report.md, git-ignored). Pages enabled via `gh api -X POST .../pages -f build_type=workflow`;
  **U: PR #28 merged**; live at https://csabajozsef.github.io/thesis_coding/.
- **D (4.3): report at docs/report.md, private** (user, 2026-12-22). Numbers only from results/ files or marked as
  thesis values; Appendix B used as the checklist.
- **U (2026-12-22): user: "lets bring the docs out to public".** Checked docs/ first: no email, credentials, local
  paths or personal details beyond what README/CLAUDE.md already show (supervisor's name). `docs/` removed from
  `.gitignore`; all four files committed; README links the report and logs. Earlier entries keep their wording
  ("private") as history.
- **U (2026-12-28): "yes"** to closing the roadmap: 0.4 marked won't do, version bumped to 1.2.0, one PR merged,
  release v1.2.0 published. **D:** minor version, because it adds experiments, the site and the report without
  changing the protocol.
