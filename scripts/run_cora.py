"""Cora under the fair protocol (roadmap 1.5/1.6): same masks for every method, selection on validation only.

Appends rows to results/cora_runs.csv and rewrites results/cora_summary.csv + .md (mean ± std over seeds).
With --quick the files are *_quick.* (git-ignored).

    uv run python scripts/run_cora.py --seeds 0                 # one seed, both split schemes
    uv run python scripts/run_cora.py --quick                   # quick_seeds from the config, node2vec 10 epochs
    uv run python scripts/run_cora.py                           # all 10 seeds (~80 min on a laptop CPU)
    uv run python scripts/run_cora.py --summary-only            # just recompute the summary from the CSV
    uv run python scripts/run_cora.py --config configs/my.yaml  # seeds, schemes, epochs from another config
"""
from __future__ import annotations

import argparse
import time

import torch

from thesis_embeddings import training
from thesis_embeddings.config import load_config
from thesis_embeddings.pipeline import CONCAT, METHODS, TUNED, run_cora
from thesis_embeddings.tuning import load_tuned
from thesis_embeddings.results import append_rows, git_commit, new_run_id
from thesis_embeddings.paths import results_dir
from thesis_embeddings.splits import SCHEMES
from thesis_embeddings.summary import summarize, summary_markdown


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/default.yaml", help="YAML config (relative to the repo root)")
    ap.add_argument("--quick", action="store_true", help="quick_seeds and quick_node2vec_epochs; *_quick.csv")
    ap.add_argument("--seeds", type=int, nargs="+", help="default: seeds (or quick_seeds) from the config")
    ap.add_argument("--schemes", nargs="+", choices=SCHEMES, help="default: split_schemes from the config")
    ap.add_argument("--methods", nargs="+", choices=METHODS + CONCAT + TUNED, default=METHODS + CONCAT,
                    help="default: all untuned methods; *_tuned use configs/tuned/ (scripts/tune.py)")
    ap.add_argument("--threads", type=int, default=1, help="torch CPU threads; 1 = bit-reproducible GNN training")
    ap.add_argument("--summary-only", action="store_true", help="skip running; recompute the summary files")
    args = ap.parse_args()
    suffix = "_quick" if args.quick else ""
    if args.summary_only:
        write_summary(suffix)
        return

    torch.set_num_threads(args.threads)
    cfg = load_config(args.config)
    seeds = args.seeds or (cfg["quick_seeds"] if args.quick else cfg["seeds"])
    schemes = args.schemes or cfg["split_schemes"]
    n2v_epochs = cfg["cora"]["quick_node2vec_epochs" if args.quick else "node2vec_epochs"]
    out = f"cora_runs{suffix}.csv"
    run_id, commit = new_run_id(), git_commit()
    _, data = training.load_dataset("Cora")
    print(f"run {run_id} at {commit}: config {args.config}, seeds {seeds}, schemes {schemes}, "
          f"node2vec epochs {n2v_epochs}, quick={args.quick}", flush=True)
    for seed in seeds:
        t0 = time.perf_counter()
        rows = run_cora(data, seed, schemes, args.methods, n2v_epochs=n2v_epochs, log=lambda m: print(m, flush=True),
                        tuned={s: load_tuned(s, args.quick) for s in schemes})
        for r in rows:
            r.update(run_id=run_id, dataset="Cora", git_commit=commit)
            r["params"] = {**r["params"], "quick": args.quick, "torch_threads": args.threads, "config": args.config}
        path = append_rows(out, rows)
        print(f"seed {seed} finished in {time.perf_counter() - t0:.0f}s -> {path}", flush=True)
    write_summary(suffix)


def write_summary(suffix: str) -> None:
    summary = summarize(f"cora_runs{suffix}.csv", f"cora_summary{suffix}.csv")
    md = summary_markdown(summary, f"Cora under the fair protocol{' (QUICK, not for reporting)' if suffix else ''}",
                          f"results/cora_runs{suffix}.csv")
    (results_dir() / f"cora_summary{suffix}.md").write_text(md, encoding="utf-8")
    print(f"wrote results/cora_summary{suffix}.csv and .md")


if __name__ == "__main__":
    main()
