"""Roadmap 1.4: the neighbour-label feature without the test-label leak, plus label propagation and C&S.

Same protocol as the thesis (Cora, seed 42, stratified 80/20, sklearn defaults) so the numbers sit next to the
leaky column of results/legacy_thesis.csv. Writes results/label_leak_fix.csv and results/label_leak_fix.md.

    uv run python scripts/run_label_leak_fix.py     # ~1 min
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score

from thesis_embeddings import legacy_protocol as lp
from thesis_embeddings import training
from thesis_embeddings.features import train_neighbor_label_distribution
from thesis_embeddings.label_methods import CS_PARAMS, LP_PARAMS, correct_and_smooth, label_propagation
from thesis_embeddings.paths import results_dir
from thesis_embeddings.results import append_rows, git_commit, new_run_id
from thesis_embeddings.utils import set_seed

OUT = "label_leak_fix.csv"


def main() -> None:
    torch.set_num_threads(1)  # >1 thread makes GNN training non-deterministic on CPU
    run_id, commit = new_run_id(), git_commit()
    _, data = training.load_dataset("Cora")
    y = data.y
    num_classes = int(y.max()) + 1
    train, test = lp.legacy_split_masks(y.numpy())
    base = {"run_id": run_id, "dataset": "Cora", "split_scheme": "legacy_random_80_20", "seed": lp.LEGACY_SEED,
            "git_commit": commit}
    rows = []

    def add(method, classifier, y_pred, runtime, params):
        yt, yp = y[test].numpy(), y_pred[test].numpy()
        for metric, fn in (("accuracy", accuracy_score), ("balanced_accuracy", balanced_accuracy_score)):
            rows.append({**base, "method": method, "classifier": classifier, "metric": metric,
                         "value": round(fn(yt, yp), 6), "runtime_s": round(runtime, 3), "params": params})

    # 1) the fixed feature, through the same 7 classifiers as the thesis
    t0 = time.perf_counter()
    nbr = train_neighbor_label_distribution(data.edge_index, y, train, num_classes).numpy()
    feats = {"neighbor_labels_trainonly": nbr, "bow_neighbor_labels_trainonly": np.hstack([data.x.numpy(), nbr])}
    for method, X in feats.items():
        for s in lp.evaluate_legacy(X, y.numpy()):
            for metric in ("accuracy", "balanced_accuracy"):
                rows.append({**base, "method": method, "classifier": s["classifier"], "metric": metric,
                             "value": round(s[metric], 6), "runtime_s": round(s["runtime_s"], 3),
                             "params": {"feature": "class distribution of training neighbours", "normalize": True}})
    print(f"train-only neighbour feature done in {time.perf_counter() - t0:.1f}s", flush=True)

    # 2) label propagation (labels only, no features)
    set_seed(lp.LEGACY_SEED)
    t0 = time.perf_counter()
    pred = label_propagation(data.edge_index, y, train)
    add("label_propagation", "(none)", pred, time.perf_counter() - t0, LP_PARAMS)

    # 3) Correct & Smooth on top of logistic regression on bag-of-words
    set_seed(lp.LEGACY_SEED)
    t0 = time.perf_counter()
    base_pred, cs_pred = correct_and_smooth(data.x.numpy(), data.edge_index, y, train)
    dt = time.perf_counter() - t0
    add("bow", "Logistic Regression (C&S base)", base_pred, dt, {"base": "LogisticRegression(max_iter=1000)"})
    add("correct_and_smooth", "Logistic Regression + C&S", cs_pred, dt, {"base": "LogisticRegression(max_iter=1000)",
                                                                         **CS_PARAMS})
    path = append_rows(OUT, rows)
    print(f"rows appended to {path} (run_id {run_id}, commit {commit})")
    write_report()


def md_table(df: pd.DataFrame) -> list[str]:
    cols = ["Classifier", *df.columns]
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for idx, row in df.iterrows():
        out.append("| " + " | ".join([str(idx), *(f"{v:.4f}" if pd.notna(v) else "" for v in row)]) + " |")
    return out


def write_report() -> None:
    """results/label_leak_fix.md from the CSVs (latest run of each)."""
    def latest(df):
        return df[df.groupby("method")["run_id"].transform("max") == df["run_id"]]
    new = latest(pd.read_csv(results_dir() / OUT))
    old = latest(pd.read_csv(results_dir() / "legacy_thesis.csv"))
    acc = lambda df, m: df[(df["method"] == m) & (df["metric"] == "accuracy")].set_index("classifier")["value"]
    table = pd.DataFrame({
        "BoW only": acc(old, "bow"),
        "BoW + neighbour labels, LEAKY (thesis)": acc(old, "bow_neighbor_labels_LEAKY"),
        "BoW + training-neighbour labels (fixed)": acc(new, "bow_neighbor_labels_trainonly"),
        "Training-neighbour labels only": acc(new, "neighbor_labels_trainonly"),
    }).round(4)
    single = new[(new["metric"] == "accuracy") & new["method"].isin(["label_propagation", "correct_and_smooth", "bow"])]
    lines = [
        "# Roadmap 1.4 — neighbour-label feature without the leak",
        "",
        "Generated by `scripts/run_label_leak_fix.py` from `results/label_leak_fix.csv` and `results/legacy_thesis.csv`.",
        "Protocol as in the thesis (Cora, seed 42, stratified 80/20, scikit-learn defaults), so only the feature changes.",
        "",
        "The thesis feature averaged the class ids of **all** neighbours using their true labels, test nodes included.",
        "The fixed feature is the class distribution of each node's **training** neighbours; test labels never enter",
        "(`tests/test_no_label_leak.py`).",
        "",
        "## Accuracy on the 20 % test split, per classifier",
        "",
        *md_table(table),
        "",
        "## Reading the table",
        "",
        f"- Mean over the 7 classifiers: leaky {table.iloc[:, 1].mean():.4f}, fixed {table.iloc[:, 2].mean():.4f}. "
        + ("The fixed feature scores **higher** although it uses less information. The thesis feature's main weakness "
           "was its encoding: it averaged class *ids* (e.g. classes 2 and 4 average to 3, an unrelated topic), while "
           "the fixed feature keeps the full distribution. The leak came on top of that."
           if table.iloc[:, 2].mean() > table.iloc[:, 1].mean() else
           "The fixed feature scores lower: part of the thesis column's accuracy came from test labels."),
        "- With an 80/20 split, 80 % of all labels are known, so most nodes have labelled neighbours; Cora's neighbours "
        "mostly share a topic. Expect these label-based methods to be much weaker with few labels (Planetoid public "
        "split: 140 training nodes; roadmap 1.5).",
        "",
        "## Graph-based label baselines (same split)",
        "",
        "| Method | Accuracy |",
        "|---|---|",
        *[f"| {r.method}: {r.classifier} | {r.value:.4f} |" for r in single.itertuples()],
        "",
        f"Run `{new['run_id'].iloc[0]}`, commit `{new['git_commit'].iloc[0]}`. One seed; error bars come with roadmap 1.6.",
    ]
    out = results_dir() / "label_leak_fix.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
