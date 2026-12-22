# CLAUDE.md — thesis_coding

Standing instructions for Claude Code in this repository. Read this first in every session.

## What this repo is

My 2025 Mathematics BSc thesis (ELTE, in Hungarian): *Graph embeddings and their applications*, comparing **node2vec**
and **GraphSAGE** on Cora node classification, plus a runtime-scaling experiment on Erdős–Rényi graphs.
I'm upgrading it into a clean, reproducible, English-language research repo with a GitHub Pages site.

- **Full map of the original repo, results and known issues:** `docs/THESIS_MAP.md`. Read it before touching experiments.
- **The plan, in order, with acceptance criteria:** `docs/ROADMAP.md`. Work only on the item I name, or the next
  unchecked one if I say "next".

## Who I am, and how to work with me

I'm a project manager learning hands-on development: git, the terminal, Python project structure and agentic coding.
This repo is my practice ground, so **teaching matters as much as finishing**.

**Learning mode (on by default).**
- Before running any git or shell command that changes something, show it and explain it in one line
  (what it does, and why now).
- For git: until I say "learning mode off", **I type** the branch, add, commit and push commands myself. You tell me
  exactly what to type and check the result afterwards (`git status`, `git log --oneline -5`).
- When you introduce a new tool or concept (uv, pytest, a GitHub Action, a PyG loader), add 2–3 sentences of
  explanation, no more.
- At the end of each work session, add a dated entry to the **Session log** at the bottom of `docs/ROADMAP.md`:
  what changed, what I learned, what's next.

## Hard rules

1. **Never** change, delete or move the tag `v1.0-thesis`, and never rewrite history on `main` (no force-push, no
   rebase of pushed commits).
2. **Never** edit the thesis PDFs.
3. **One roadmap item = one branch = one pull request.** Branch names: `chore/…`, `fix/…`, `feat/…`, `docs/…`,
   `exp/…` (experiments). Commit messages in Conventional Commits style (`fix: remove test-label leak from LP feature`).
4. **Ask before anything that leaves my machine or is hard to undo:** pushing, opening or merging a PR, creating a
   release, enabling GitHub Pages, deleting files that are tracked in git.
5. Don't delete the original notebooks. When a roadmap item says to retire one, move it to `legacy/` with `git mv`
   (note: `archive/` is git-ignored in this repo, so don't use that name).
6. Laptop budget: if a run will take more than ~10 minutes on CPU, tell me the estimate first and offer a `--quick`
   setting (fewer seeds/epochs) for development.
7. Don't invent numbers. Every result quoted in the README, site or docs must come from a file in `results/`
   produced by a committed script.

## Experiment rules (the fair protocol)

These fix the weaknesses listed in `docs/THESIS_MAP.md` §8. Every new or refactored experiment follows them.

- **Splits:** train/val/test masks are created by one function (`make_splits(data, seed, scheme)`) and the same masks
  are passed to everything: GNN training, embedding evaluation, sklearn classifiers. Schemes: Planetoid public split
  and random stratified 60/20/20.
- **Never select on test.** Epochs, early stopping, p/q and hyperparameters are chosen on validation. Test is scored
  once per run.
- **No label leakage.** Any feature computed from labels may only use labels of training nodes. There is a test for
  this; keep it passing.
- **Seeds:** at least 10 seeds for headline results (3 in `--quick` mode). Seed everything through one helper.
- **Results as data:** every run appends one row to a CSV in `results/` (method, dataset, split scheme, seed, metric,
  value, runtime, git commit hash). Summaries (mean ± std) are computed from the CSVs, not copied from notebook output.
- **Scripts run, notebooks tell the story.** Experiments live in `scripts/` and `src/`; notebooks read `results/` and
  plot.
- **Runtime measurements:** fix the thread count, do a warm-up run, repeat ≥5 times, report the median; time phases
  separately (walks, skip-gram, GNN epoch); vary one factor at a time.

## Repo layout (target — built up by the roadmap)

```
src/thesis_embeddings/   package: data.py, splits.py, models.py, evaluate.py, walks.py, utils.py
scripts/                 run_cora.py, run_scaling.py, run_bfs_dfs.py, export_site_data.py
configs/                 default.yaml (+ per-experiment configs)
results/                 CSV/JSON outputs (committed)
notebooks/               story notebooks that read results/
legacy/                  original thesis notebooks, moved here unchanged except import fixes
tests/                   pytest
docs/                    THESIS_MAP.md, ROADMAP.md, DECISIONS.md, report.md (public since 2026-12-22)
site/                    GitHub Pages site (static HTML + site/data/*.json)
```

## Commands

Keep this section current.

```bash
uv sync                       # create/refresh .venv from uv.lock (Python 3.12 is fetched by uv if missing)
uv lock                       # re-resolve after editing dependencies in pyproject.toml; commit uv.lock
uv run python -c "import thesis_embeddings"  # run anything inside the environment (package is installed editable)
uv run pytest                 # run tests (~5 s; CI runs the same on every PR: .github/workflows/ci.yml)
uv run python scripts/run_legacy.py [--quick]   # thesis protocol re-run -> results/legacy_thesis.csv (~8-25 min, mostly node2vec)
uv run python scripts/compare_legacy.py         # -> results/legacy_vs_thesis.md
uv run python scripts/run_label_leak_fix.py     # 1.4: leak-free neighbour labels, LP, C&S (~20 s)
uv run python scripts/run_cora.py [--quick] [--seeds 0 1] [--schemes public]   # fair protocol, 10 seeds (~80 min)
                              #   -> results/cora_runs.csv + cora_summary.csv/.md (--summary-only to just re-summarise)
uv run python scripts/update_readme.py         # README results table from results/cora_summary.csv (a test checks it)
uv run python scripts/tune.py [--quick] [--models node2vec]   # 3.2: Optuna tuning on validation -> configs/tuned/
uv run python scripts/run_scaling.py [--quick] [--summary-only] # 3.4: ER runtime study -> results/runtime*.csv/.md (~50 min)
uv sync --project envs/pecanpy                  # separate PecanPy env (numpy<2), needed by run_pecanpy.py
uv run python scripts/run_pecanpy.py [--quick]  # 3.5: PecanPy vs ours, timing + Cora accuracy (~25 min AC, ~55 battery)
uv run python scripts/run_bfs_dfs.py [--quick] [--summary-only]  # 3.6: BFS vs DFS on SBM vs role graphs (~30 min)
uv run python scripts/run_heterophily.py [--quick] [--datasets ...]  # 3.7: roman-empire, amazon-ratings, Cora (~90 min)
uv run python scripts/run_property_map.py [--quick] [--sweeps ...]   # 3.9: one property at a time (~35 min)
uv run python scripts/export_site_data.py [--tables-only]  # 4.1: site/data/*.json (+ projector TSVs); ~20 min, tables: seconds
                              #   re-run --tables-only after any results/ change (tests/test_site_data.py checks it)
cd site && python3 -m http.server 8765        # 4.2: preview the site at http://localhost:8765
                              #   live: https://csabajozsef.github.io/thesis_coding/ (redeployed by pages.yml on merges touching site/)
```

Notebooks: pick the `.venv` Python as the Jupyter kernel (ipykernel is in the dev group). Legacy notebooks import
`from thesis_embeddings import ...`; their data/figure paths are still the thesis originals until item 1.2.
Dependency groups: `dev` (pytest, ipykernel) and `legacy` (python-louvain), both installed by default.

In code, never hard-code paths or seeds: use `thesis_embeddings.paths` (`data_dir()`, `models_dir()`,
`results_dir()`, `plots_dir()`, all relative to the repo root), `thesis_embeddings.config.load_config()` for
`configs/default.yaml` (seeds, quick_seeds, legacy_seed, split_scheme) and `thesis_embeddings.utils.set_seed(seed)`.

## Tech notes

- Stack (pinned in `pyproject.toml`, verified 2026-12-20): Python 3.12, PyTorch 2.12.1, PyG 2.8.1, pyg-lib 0.7.0,
  NumPy 2, managed with **uv**. PyG 2.8 supports PyTorch 2.9–2.12 even though PyPI has newer torch; pyg-lib has macOS
  arm64 wheels only for torch 2.12. pyg-lib is **not on PyPI**: it comes from `https://data.pyg.org/whl/` via
  `[tool.uv] find-links`. On Linux (CI) torch comes from the PyTorch CPU index. Re-check PyG's install docs before
  bumping torch.
- **Biased walks: PyG `Node2Vec` does NOT support p, q ≠ 1** (verified 2026-12-20): in PyG 2.8.1 it only uses
  pyg-lib, which raises `Uniform sampling required for now`; torch-cluster has no wheel for torch 2.12. For p, q ≠ 1
  use `thesis_embeddings.walks.BiasedNode2Vec` (own rejection-sampling walker, added in 3.2; PyG's sampler is kept
  at p = q = 1). `tests/test_smoke.py` keeps an xfail test that flips when PyG supports it.
- **Reproducibility needs 1 torch thread:** with more CPU threads, full-batch GraphSAGE training is not
  bit-reproducible (same seed, different embeddings; verified 2026-12-20). node2vec is deterministic either way and
  no slower on 1 thread. Scripts default to `--threads 1`; `tests/test_determinism.py` guards it.
- PecanPy lives in a **separate uv project, `envs/pecanpy`** (numpy<2, because its dependency `nptyping` breaks on
  NumPy 2). gensim itself is in the main env (4.4 supports NumPy 2; it prints a harmless
  `Exception ignored in ... our_dot_float` line per training). Only `scripts/pecanpy_embed.py` runs there, as a subprocess of `scripts/run_pecanpy.py`; it must not
  import `thesis_embeddings`.
- **Timing runs: check the power state.** macOS Low Power Mode (on battery) roughly halves single-thread speed.
  `thesis_embeddings.utils.power_state()` is recorded in timing rows; compare absolute times only within one run.
- I work on a **MacBook (macOS, zsh terminal)**, CPU only. Install CLI tools with Homebrew. Check the PyG install
  docs for macOS support of `pyg-lib` before pinning; if a wheel is missing for my Python/PyTorch combination, say so
  and propose the nearest working combination rather than building from source. Don't rely on Apple's MPS GPU backend
  for PyG.
- The original thesis code was written on Windows: expect `\` paths, CRLF line endings and a UTF-16
  `requirements.txt` in legacy files.
- No DOI / Zenodo for this repo (decided December 2026). Citation is via `CITATION.cff` only.
- Original code used seed 42 everywhere, Python 3.10, PyG 2.6.1.
