# Graph embeddings and their applications - Matematics BSc thesis

[![CI](https://github.com/csabajozsef/thesis_coding/actions/workflows/ci.yml/badge.svg)](https://github.com/csabajozsef/thesis_coding/actions/workflows/ci.yml)

## Content

This repo contains all the code used in the thesis.
The thesis includes two tasks, the first one is a node classification using node2vec and GraphSage, the second one is testing the runtimes of the algorithms on artifically created graphs. The original notebooks are in `legacy/` (`experiment_one/`, `experiment_two/`, `unfinished_experiments/`, and the front-page `demos/`).
The [thesis](/Full%20thesis%20-%20Gráfbeágyazások%20és%20alkalmazásaik.pdf) is written in Hungarian; however, an English [summary](/Thesis%20summary%20(English).pdf) is also available.

## Quick start

```bash
git clone https://github.com/csabajozsef/thesis_coding.git && cd thesis_coding
uv sync                                         # Python 3.12 environment from uv.lock
uv run pytest                                   # tests (~5 s)
uv run python scripts/run_cora.py --quick       # Cora table, 3 seeds (~8 min on a laptop CPU)
uv run python scripts/run_cora.py               # full table, 10 seeds (~70 min)
```

The table lands in `results/cora_summary.md` (`results/cora_summary_quick.md` with `--quick`);
`notebooks/01_cora_results.ipynb` reads `results/` and plots it.

## The sources

The two main papers I used for the thesis are the introductory paper on [node2vec](https://arxiv.org/abs/1607.00653) and [GraphSAGE](https://arxiv.org/abs/1706.02216)
The other citations can be found at the end of the Hungarian version of the thesis.

## How to use this repo

The environment is managed with [uv](https://docs.astral.sh/uv/) (Python 3.12, PyTorch 2.12, PyTorch Geometric 2.8):

```bash
uv sync
```

The code runs on CPU. The thesis itself used Python 3.10.4 and PyG 2.6.1; the original Windows `pip freeze` is kept
in `legacy/requirements-thesis-windows.txt` for reference. The exact thesis version is the tag `v1.0-thesis`.
The helper modules are in the `thesis_embeddings` package under `src/`.