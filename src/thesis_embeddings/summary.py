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


# Headline view: one classifier per method, fixed in advance. Feature/embedding methods use logistic regression;
# picking each method's best classifier by its test score would be selection on test.
HEADLINE = {  # method -> (display label, classifier)
    "bow": ("Bag-of-words features", "Logistic Regression"),
    "mlp": ("MLP on bag-of-words (end-to-end)", "(end-to-end)"),
    "bow_trainnbr_labels": ("BoW + training-neighbour label counts", "Logistic Regression"),
    "label_propagation": ("Label propagation", "(none)"),
    "node2vec": ("node2vec embeddings", "Logistic Regression"),
    "graphsage_unsup": ("GraphSAGE embeddings (unsupervised, thesis 1-hop loss)", "Logistic Regression"),
    "graphsage_unsup_rw": ("GraphSAGE embeddings (paper loss, full-batch)", "Logistic Regression"),
    "graphsage_unsup_rw_sampled": ("GraphSAGE embeddings (paper loss, sampled 25/10)", "Logistic Regression"),
    "dgi": ("Deep Graph Infomax embeddings (self-supervised)", "Logistic Regression"),
    "bow_node2vec": ("Bag-of-words ‖ node2vec (concatenated)", "Logistic Regression"),
    "bow_node2vec_mlp": ("MLP on bag-of-words ‖ node2vec", "(end-to-end)"),
    "bow_node2vec_gcn": ("GCN on bag-of-words ‖ node2vec", "(end-to-end)"),
    "bow_dgi": ("Bag-of-words ‖ DGI (concatenated)", "Logistic Regression"),
    "sgc": ("SGC", "(end-to-end)"),
    "gcn": ("GCN", "(end-to-end)"),
    "gat": ("GAT", "(end-to-end)"),
    "appnp": ("APPNP", "(end-to-end)"),
    "graphsage_sup": ("GraphSAGE (supervised, end-to-end)", "(end-to-end)"),
    "correct_and_smooth": ("Correct & Smooth (on LR)", "Logistic Regression + C&S"),
}
SCHEME_LABELS = {"public": "Public split (140 labels)", "random_60_20_20": "Random 60/20/20"}
README_START, README_END = "<!-- cora-table:start -->", "<!-- cora-table:end -->"


def headline(summary: pd.DataFrame) -> pd.DataFrame:
    """Test-accuracy rows of the HEADLINE (method, classifier) pairs, in HEADLINE order."""
    acc = summary[summary["metric"] == "accuracy"]
    rows = [acc[(acc["method"] == m) & (acc["classifier"] == c)] for m, (_, c) in HEADLINE.items()]
    return pd.concat(rows, ignore_index=True)


def readme_table(summary: pd.DataFrame, source: str = "results/cora_summary.csv") -> str:
    """Markdown block for the README, generated from the summary CSV (scripts/update_readme.py writes it)."""
    h = headline(summary)
    schemes = [s for s in SCHEME_LABELS if s in set(h["split_scheme"])]
    best = h.groupby("split_scheme")["mean"].max()
    seeds = sorted(set(h["n_seeds"]))
    commits = sorted(set(" ".join(h["git_commits"]).split()))
    lines = ["| Method | " + " | ".join(SCHEME_LABELS[s] for s in schemes) + " |", "|---" * (len(schemes) + 1) + "|"]
    for m, (label, _) in HEADLINE.items():
        cells = []
        for s in schemes:
            r = h[(h["method"] == m) & (h["split_scheme"] == s)]
            if r.empty:
                cells.append("–")
                continue
            r = r.iloc[0]
            cell = f"{r['mean']:.3f} ± {r['std']:.3f}" + ("" if len(seeds) == 1 else f" (n={r['n_seeds']})")
            cells.append(f"**{cell}**" if r["mean"] == best[s] else cell)
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    n = f"{seeds[0]} seeds" if len(seeds) == 1 else "n seeds per cell"
    note = (f"Test accuracy on Cora, mean ± std over {n}; best per split in bold. Generated from `{source}` "
            f"(commit {', '.join(commits)}) by `scripts/update_readme.py`.")
    return "\n".join([README_START, note, "", *lines, README_END])


TUNING_START, TUNING_END = "<!-- cora-tuning:start -->", "<!-- cora-tuning:end -->"


def readme_tuning_table(summary: pd.DataFrame, source: str = "results/cora_summary.csv") -> str:
    """Default vs tuned test accuracy for every HEADLINE method that has `<method>_tuned` rows (scored with the
    method's fixed headline classifier, e.g. logistic regression for node2vec)."""
    acc = summary[summary["metric"] == "accuracy"].set_index(["method", "split_scheme", "classifier"])
    schemes = [s for s in SCHEME_LABELS if s in set(acc.index.get_level_values(1))]
    head = "| Model | " + " | ".join(f"{SCHEME_LABELS[s]}: default | tuned" for s in schemes) + " |"
    lines = [head, "|---" * (1 + 2 * len(schemes)) + "|"]
    seeds, commits = set(), set()

    def cell(key):
        if key not in acc.index:
            return "–"
        r = acc.loc[key]
        seeds.add(int(r["n_seeds"]))
        commits.update(r["git_commits"].split())
        return f"{r['mean']:.3f} ± {r['std']:.3f}"

    for m, (label, clf) in HEADLINE.items():
        if not any((f"{m}_tuned", s, clf) in acc.index for s in schemes):
            continue
        lines.append(f"| {label} | " + " | ".join(f"{cell((m, s, clf))} | {cell((f'{m}_tuned', s, clf))}"
                                                  for s in schemes) + " |")
    n = f"{min(seeds)} seeds" if len(seeds) == 1 else "seeds per cell vary"
    note = (f"Test accuracy, mean ± std over {n}. Tuned = best of the same Optuna budget per model, chosen on "
            f"validation accuracy only (`scripts/tune.py`, configs in `configs/tuned/`). Generated from `{source}` "
            f"(commits {', '.join(sorted(commits))}) by `scripts/update_readme.py`.")
    return "\n".join([TUNING_START, note, "", *lines, TUNING_END])


def replace_block(text: str, block: str, start_marker: str = README_START, end_marker: str = README_END) -> str:
    """Swap the start_marker..end_marker block in text for block."""
    start, end = text.index(start_marker), text.index(end_marker) + len(end_marker)
    return text[:start] + block + text[end:]
