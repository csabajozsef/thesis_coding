"""Summary = mean/std over the latest row per seed."""
import pandas as pd

from thesis_embeddings.summary import latest_rows, summarize


def test_latest_row_per_seed_wins_and_stats(tmp_path):
    rows = [
        dict(run_id="A", method="m", classifier="c", split_scheme="s", seed=0, metric="accuracy", value=0.5, git_commit="x"),
        dict(run_id="B", method="m", classifier="c", split_scheme="s", seed=0, metric="accuracy", value=0.7, git_commit="y"),
        dict(run_id="B", method="m", classifier="c", split_scheme="s", seed=1, metric="accuracy", value=0.9, git_commit="y"),
    ]
    runs = tmp_path / "runs.csv"
    pd.DataFrame(rows).to_csv(runs, index=False)
    assert len(latest_rows(pd.DataFrame(rows))) == 2
    s = summarize(runs, tmp_path / "summary.csv").iloc[0]
    assert s["mean"] == 0.8 and s["n_seeds"] == 2 and abs(s["std"] - 0.1414) < 1e-4 and s["git_commits"] == "y"
