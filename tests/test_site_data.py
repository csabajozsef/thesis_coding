"""4.1: the site's JSON tables are straight copies of results/ (like the README table test)."""
import json

import pandas as pd
import pytest

from thesis_embeddings.paths import repo_root, results_dir
from thesis_embeddings.summary import headline

SITE = repo_root() / "site" / "data"
pytestmark = pytest.mark.skipif(not (SITE / "results_summary.json").exists(), reason="site data not exported")


def test_results_summary_matches_csv():
    site = pd.DataFrame(json.loads((SITE / "results_summary.json").read_text())["cora"])
    csv = headline(pd.read_csv(results_dir() / "cora_summary.csv"))
    assert len(site) == len(csv)
    assert (site["mean"].round(6) == csv["mean"].round(6)).all(), "re-run scripts/export_site_data.py --tables-only"


@pytest.mark.parametrize("name,csv", [("bfs_dfs.json", "bfs_dfs_summary.csv"), ("heterophily.json", "heterophily_summary.csv"),
                                      ("property_map.json", "property_map_summary.csv"), ("runtime.json", "runtime_summary.csv")])
def test_tables_match_csv(name, csv):
    site = pd.DataFrame(json.loads((SITE / name).read_text())["summary"])
    ref = pd.read_csv(results_dir() / csv)
    assert len(site) == len(ref), f"re-run scripts/export_site_data.py --tables-only ({name})"


def test_points_shape():
    p = SITE / "cora_points.json"
    if not p.exists():
        pytest.skip("points not exported")
    d = json.loads(p.read_text())
    n = len(d["nodes"])
    for m in d["methods"].values():
        assert len(m["umap"]) == len(m["tsne"]) == len(m["correct"]) == n
