"""CLAUDE.md rule 7: numbers in the README come from results/, so the README table must match the summary CSV."""
import pandas as pd

from thesis_embeddings.paths import repo_root, results_dir
from thesis_embeddings.summary import HEADLINE, README_END, README_START, headline, readme_table


def test_readme_table_matches_summary_csv():
    readme = (repo_root() / "README.md").read_text(encoding="utf-8")
    block = readme[readme.index(README_START): readme.index(README_END) + len(README_END)]
    expected = readme_table(pd.read_csv(results_dir() / "cora_summary.csv"))
    assert block == expected, "README table is stale: run `uv run python scripts/update_readme.py`"


def test_headline_has_every_method_for_both_splits():
    h = headline(pd.read_csv(results_dir() / "cora_summary.csv"))
    assert len(h) == 2 * len(HEADLINE)
