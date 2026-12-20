"""Results helper: header once, params as JSON, unknown columns rejected."""
import csv
import json

import pytest

from thesis_embeddings.results import COLUMNS, append_rows, git_commit


def test_append_rows_writes_header_once(tmp_path):
    f = tmp_path / "r.csv"
    append_rows(f, [{"method": "m", "metric": "accuracy", "value": 0.5, "params": {"epochs": 3}}])
    append_rows(f, [{"method": "m2", "metric": "accuracy", "value": 0.6}])
    rows = list(csv.DictReader(open(f)))
    assert list(rows[0]) == COLUMNS
    assert [r["method"] for r in rows] == ["m", "m2"]
    assert json.loads(rows[0]["params"]) == {"epochs": 3}


def test_unknown_column_rejected(tmp_path):
    with pytest.raises(ValueError):
        append_rows(tmp_path / "r.csv", [{"methd": "typo"}])


def test_git_commit_looks_like_a_hash():
    c = git_commit()
    assert c == "unknown" or len(c.split("-")[0]) >= 7
