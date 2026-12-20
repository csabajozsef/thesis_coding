"""Summaries are computed from the run CSVs, never copied from notebook output (CLAUDE.md "Results as data")."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from thesis_embeddings.paths import results_dir

KEY = ["method", "classifier", "split_scheme", "metric"]


def latest_rows(runs: pd.DataFrame) -> pd.DataFrame:
    """One row per (method, classifier, scheme, seed, metric): the most recent run wins (re-running a seed replaces it)."""
    return runs.sort_values("run_id").drop_duplicates(KEY + ["seed"], keep="last")


def summarize(runs_csv: str | Path, out_csv: str | Path) -> pd.DataFrame:
    """Write mean, std (ddof=1), n and seeds per (method, classifier, scheme, metric)."""
    runs = latest_rows(pd.read_csv(results_dir() / runs_csv))
    g = runs.groupby(KEY)
    summary = g["value"].agg(mean="mean", std="std", n_seeds="count").reset_index()
    summary["seeds"] = g["seed"].apply(lambda s: " ".join(map(str, sorted(s)))).values
    summary["git_commits"] = g["git_commit"].apply(lambda s: " ".join(sorted(set(s)))).values
    summary["mean"] = summary["mean"].round(4)
    summary["std"] = summary["std"].round(4)
    summary.to_csv(results_dir() / out_csv, index=False)
    return summary


def summary_markdown(summary: pd.DataFrame, title: str, source: str) -> str:
    """Test accuracy as mean ± std, one column per split scheme, best mean per scheme in bold."""
    acc = summary[summary["metric"] == "accuracy"].copy()
    acc["cell"] = acc.apply(lambda r: f"{r['mean']:.3f} ± {r['std']:.3f}" if pd.notna(r["std"]) else f"{r['mean']:.3f}",
                            axis=1)
    schemes = sorted(acc["split_scheme"].unique())
    best = acc.groupby("split_scheme")["mean"].max()
    rows = []
    for (method, clf), grp in acc.groupby(["method", "classifier"]):
        cells = []
        for s in schemes:
            r = grp[grp["split_scheme"] == s]
            if r.empty:
                cells.append("")
                continue
            r = r.iloc[0]
            cell = f"{r['cell']} (n={r['n_seeds']})"
            cells.append(f"**{cell}**" if r["mean"] == best[s] else cell)
        rows.append(f"| {method} | {clf} | " + " | ".join(cells) + " |")
    head = [f"# {title}", "", f"Generated from `{source}` by `scripts/run_cora.py` (or `--summary-only`). "
            "Test accuracy, mean ± sample std over seeds; n = number of seeds. Selection (epochs, early stopping) "
            "used validation only; test was scored once per run. Best mean per split in bold.", "",
            "| Method | Classifier | " + " | ".join(schemes) + " |", "|---|---|" + "---|" * len(schemes)]
    return "\n".join(head + rows) + "\n"
