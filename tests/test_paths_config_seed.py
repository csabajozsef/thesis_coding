"""Roadmap 1.2: paths are repo-relative, config loads, set_seed makes runs repeatable."""
import os
import random

import numpy as np
import torch

from thesis_embeddings import paths
from thesis_embeddings.config import load_config
from thesis_embeddings.utils import set_seed


def test_repo_root_has_pyproject():
    assert (paths.repo_root() / "pyproject.toml").is_file()


def test_dirs_do_not_depend_on_working_directory(tmp_path):
    before = paths.data_dir(create=False)
    old = os.getcwd()
    try:
        os.chdir(tmp_path)
        assert paths.data_dir(create=False) == before
    finally:
        os.chdir(old)
    assert before == paths.repo_root() / "data"
    assert paths.results_dir(create=False) == paths.repo_root() / "results"


def test_default_config():
    cfg = load_config()
    assert len(cfg["seeds"]) >= 10
    assert len(cfg["quick_seeds"]) == 3
    assert cfg["legacy_seed"] == 42
    assert set(cfg["split_schemes"]) <= {"public", "random_60_20_20"}
    assert cfg["cora"]["node2vec_epochs"] > cfg["cora"]["quick_node2vec_epochs"] > 0


def _draws():
    return random.random(), float(np.random.rand()), float(torch.rand(1))


def test_set_seed_is_repeatable():
    set_seed(123)
    a = _draws()
    set_seed(123)
    assert _draws() == a
    set_seed(124)
    assert _draws() != a
