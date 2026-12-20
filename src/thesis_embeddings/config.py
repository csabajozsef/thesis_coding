"""Load experiment configuration from ``configs/*.yaml``."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from thesis_embeddings.paths import repo_root


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Return the config as a dict. ``path`` defaults to ``configs/default.yaml``; relative paths are taken from the
    repository root, so the result does not depend on the current working directory."""
    path = Path(path) if path is not None else Path("configs") / "default.yaml"
    if not path.is_absolute():
        path = repo_root() / path
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)
