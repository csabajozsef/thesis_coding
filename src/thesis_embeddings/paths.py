"""Repository-relative paths, independent of the current working directory.

The repository root is found from this file's location (the package is installed in editable mode), so scripts and
notebooks resolve the same folders wherever they are started from. Folder names come from ``configs/default.yaml``.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import yaml


@lru_cache(maxsize=1)
def repo_root() -> Path:
    """The folder that contains ``pyproject.toml`` (searched upwards from this file)."""
    for parent in Path(__file__).resolve().parents:
        if (parent / "pyproject.toml").is_file():
            return parent
    raise FileNotFoundError("Could not find the repository root (no pyproject.toml above thesis_embeddings).")


@lru_cache(maxsize=1)
def _dirs() -> dict[str, str]:
    with open(repo_root() / "configs" / "default.yaml", encoding="utf-8") as fh:
        return yaml.safe_load(fh)["paths"]


def _dir(key: str, create: bool) -> Path:
    path = repo_root() / _dirs()[key]
    if create:
        path.mkdir(parents=True, exist_ok=True)
    return path


def data_dir(create: bool = True) -> Path:
    """``data/``: downloaded datasets and generated graphs (git-ignored)."""
    return _dir("data_dir", create)


def models_dir(create: bool = True) -> Path:
    """``data/models/``: saved model weights (git-ignored)."""
    return _dir("models_dir", create)


def results_dir(create: bool = True) -> Path:
    """``results/``: CSV/JSON results (committed)."""
    return _dir("results_dir", create)


def plots_dir(create: bool = True) -> Path:
    """``plots/``: figures (git-ignored)."""
    return _dir("plots_dir", create)
