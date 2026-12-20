"""Roadmap 1.3: re-run the thesis's original Cora protocol in today's environment.

Writes one row per (method, classifier, metric) to results/legacy_thesis.csv (results/legacy_thesis_quick.csv with
--quick). Compare with the thesis using scripts/compare_legacy.py.

    uv run python scripts/run_legacy.py            # full: node2vec 40 epochs (~8-25 min on a laptop CPU)
    uv run python scripts/run_legacy.py --quick    # node2vec 3 epochs (~5 min), for development only
"""
from __future__ import annotations

import argparse
import time

import torch

from thesis_embeddings import legacy_protocol as lp
from thesis_embeddings import training
from thesis_embeddings.results import append_rows, git_commit, new_run_id

METHODS = list(lp.TABULAR_COLUMNS) + ["node2vec", "graphsage_unsup_mean"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="node2vec 3 epochs; writes legacy_thesis_quick.csv")
    ap.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    ap.add_argument("--threads", type=int, default=1, help="torch CPU threads; 1 = bit-reproducible GNN training")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    out_file = "legacy_thesis_quick.csv" if args.quick else "legacy_thesis.csv"
    run_id, commit = new_run_id(), git_commit()
    n2v_epochs = 3 if args.quick else lp.NODE2VEC_EPOCHS
    _, data = training.load_dataset("Cora")
    tabular = None

    for method in args.methods:
        t0 = time.perf_counter()
        if method in lp.TABULAR_COLUMNS:
            if tabular is None:
                tabular = lp.tabular_features(data)
            X = lp.TABULAR_COLUMNS[method](tabular).to_numpy()
            params = {"features": method}
        elif method == "node2vec":
            X = lp.node2vec_embeddings(data, epochs=n2v_epochs)
            params = {**lp.NODE2VEC_PARAMS, "epochs": n2v_epochs}
        else:
            X = lp.graphsage_unsup_embeddings(data)
            params = {"aggr": "mean", "hidden": 64, "layers": 2, "out": 32, "dropout": 0.5, "lr": 0.005,
                      "epochs": lp.GRAPHSAGE_EPOCHS, "loss": "1-hop edges + 5 uniform negatives"}
        params.update({"embed_or_feature_time_s": round(time.perf_counter() - t0, 2), "torch_threads": args.threads,
                       "quick": args.quick})
        scores = lp.evaluate_legacy(X, data.y.cpu().numpy())
        rows = [
            {"run_id": run_id, "method": method, "classifier": s["classifier"], "dataset": "Cora",
             "split_scheme": "legacy_random_80_20", "seed": lp.LEGACY_SEED, "metric": metric,
             "value": round(s[metric], 6), "runtime_s": round(s["runtime_s"], 3), "params": params,
             "git_commit": commit}
            for s in scores for metric in ("accuracy", "balanced_accuracy")
        ]
        path = append_rows(out_file, rows)
        best = max(scores, key=lambda s: s["accuracy"])
        print(f"{method:28s} done in {time.perf_counter() - t0:6.1f}s  best acc {best['accuracy']:.4f} ({best['classifier']})",
              flush=True)
    print(f"rows appended to {path} (run_id {run_id}, commit {commit})")


if __name__ == "__main__":
    main()
