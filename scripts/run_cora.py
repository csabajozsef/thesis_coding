"""Cora under the fair protocol (roadmap 1.5/1.6): same masks for every method, selection on validation only.

Appends rows to results/cora_runs.csv (results/cora_runs_quick.csv with --quick).

    uv run python scripts/run_cora.py --seeds 0                 # one seed, both split schemes
    uv run python scripts/run_cora.py --quick                   # quick_seeds from the config, node2vec 10 epochs
"""
from __future__ import annotations

import argparse
import time

import torch

from thesis_embeddings import training
from thesis_embeddings.config import load_config
from thesis_embeddings.pipeline import METHODS, run_cora
from thesis_embeddings.results import append_rows, git_commit, new_run_id
from thesis_embeddings.splits import SCHEMES


def main() -> None:
    cfg = load_config()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="quick_seeds, node2vec 10 epochs, *_quick.csv")
    ap.add_argument("--seeds", type=int, nargs="+", help="default: seeds (or quick_seeds) from the config")
    ap.add_argument("--schemes", nargs="+", choices=SCHEMES, default=list(SCHEMES))
    ap.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    seeds = args.seeds or (cfg["quick_seeds"] if args.quick else cfg["seeds"])
    out = "cora_runs_quick.csv" if args.quick else "cora_runs.csv"
    run_id, commit = new_run_id(), git_commit()
    _, data = training.load_dataset("Cora")
    print(f"run {run_id} at {commit}: seeds {seeds}, schemes {args.schemes}, quick={args.quick}", flush=True)
    for seed in seeds:
        t0 = time.perf_counter()
        rows = run_cora(data, seed, args.schemes, args.methods, quick=args.quick, log=lambda m: print(m, flush=True))
        for r in rows:
            r.update(run_id=run_id, dataset="Cora", git_commit=commit)
            r["params"] = {**r["params"], "quick": args.quick, "torch_threads": args.threads}
        path = append_rows(out, rows)
        print(f"seed {seed} finished in {time.perf_counter() - t0:.0f}s -> {path}", flush=True)


if __name__ == "__main__":
    main()
