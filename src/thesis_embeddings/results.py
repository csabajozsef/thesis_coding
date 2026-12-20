"""Results as data: append one row per measurement to a CSV in ``results/`` (CLAUDE.md "Results as data")."""
from __future__ import annotations

import csv
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from thesis_embeddings.paths import repo_root, results_dir

COLUMNS = [
    "run_id", "method", "classifier", "dataset", "split_scheme", "seed",
    "metric", "value", "runtime_s", "params", "git_commit",
]


def git_commit() -> str:
    """Short hash of HEAD, with ``-dirty`` if tracked files have uncommitted changes (so results can be traced)."""
    def git(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=repo_root(), capture_output=True, text=True, check=True).stdout.strip()
    try:
        commit = git("rev-parse", "--short", "HEAD")
        dirty = git("status", "--porcelain", "--untracked-files=no")
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"
    return commit + ("-dirty" if dirty else "")


def new_run_id() -> str:
    """UTC timestamp identifying one invocation of a script; all its rows share it."""
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def append_rows(filename: str | Path, rows: Iterable[dict[str, Any]]) -> Path:
    """Append rows to ``results/<filename>`` (header written if the file is new). ``params`` dicts become JSON."""
    path = Path(filename)
    if not path.is_absolute():
        path = results_dir() / path
    new_file = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=COLUMNS)
        if new_file:
            writer.writeheader()
        for row in rows:
            row = dict(row)
            if isinstance(row.get("params"), dict):
                row["params"] = json.dumps(row["params"], sort_keys=True)
            unknown = set(row) - set(COLUMNS)
            if unknown:
                raise ValueError(f"unknown result columns: {sorted(unknown)}")
            writer.writerow(row)
    return path
