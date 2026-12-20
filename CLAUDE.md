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
docs/                    THESIS_MAP.md, ROADMAP.md, and the GitHub Pages site (later)
```

## Commands

Filled in by roadmap item 1.1; keep this section current.

```bash
# uv sync                     # create/refresh the environment from uv.lock
# uv run pytest               # run tests
# uv run python scripts/...   # run an experiment
```

## Tech notes

- Target stack: Python 3.12, PyTorch Geometric 2.8.x, PyTorch 2.12.x (PyG 2.8 supports PyTorch 2.9–2.12), pyg-lib,
  scikit-learn, managed with **uv** (`pyproject.toml` + `uv.lock`). **Check the latest compatible versions on PyPI
  and the PyG install docs at install time**; these pins come from research done in December 2026.
- **Open question to verify early:** whether PyG's built-in `Node2Vec` still honours p, q ≠ 1 after the move from
  torch-cluster to pyg-lib random walks. Roadmap item 2.3 adds a test. Until it passes, use PecanPy for biased walks.
- I work on a **MacBook (macOS, zsh terminal)**, CPU only. Install CLI tools with Homebrew. Check the PyG install
  docs for macOS support of `pyg-lib` before pinning; if a wheel is missing for my Python/PyTorch combination, say so
  and propose the nearest working combination rather than building from source. Don't rely on Apple's MPS GPU backend
  for PyG.
- The original thesis code was written on Windows: expect `\` paths, CRLF line endings and a UTF-16
  `requirements.txt` in legacy files.
- No DOI / Zenodo for this repo (decided December 2026). Citation is via `CITATION.cff` only.
- Original code used seed 42 everywhere, Python 3.10, PyG 2.6.1.
