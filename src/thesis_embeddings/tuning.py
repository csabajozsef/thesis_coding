"""Fair, light hyperparameter tuning (roadmap 3.2): the same trial budget for every model, chosen on validation only.

Every model shares the optimiser and input ranges (learning rate, weight decay, feature normalisation); the
architecture ranges are per model. Trial 0 is always the paper default, so tuning can't do worse on validation.
"""
from __future__ import annotations

from pathlib import Path

import yaml

from thesis_embeddings.models import COMMON_DEFAULTS, SUPERVISED
from thesis_embeddings.paths import repo_root

HIDDEN = [16, 32, 64, 128, 256]


def suggest(trial, name: str) -> dict:
    """Sample one configuration of ``name`` from its search space."""
    hp = {"lr": trial.suggest_float("lr", 1e-3, 0.3, log=True),
          "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True),
          "normalize_features": trial.suggest_categorical("normalize_features", [False, True])}
    if name in ("graphsage_sup", "mlp", "gcn", "appnp"):
        hp["hidden"] = trial.suggest_categorical("hidden", HIDDEN)
        hp["layers"] = trial.suggest_int("layers", 2, 3)
        hp["dropout"] = trial.suggest_float("dropout", 0.0, 0.8)
    if name == "gat":
        hp["hidden"] = trial.suggest_categorical("hidden", [4, 8, 16])   # per head
        hp["heads"] = trial.suggest_categorical("heads", [4, 8])
        hp["layers"] = trial.suggest_int("layers", 2, 3)
        hp["dropout"] = trial.suggest_float("dropout", 0.0, 0.8)
    if name == "sgc":
        hp["K"] = trial.suggest_int("K", 1, 4)
    if name == "appnp":
        hp["K"] = trial.suggest_categorical("K", [5, 10, 20])
        hp["alpha"] = trial.suggest_float("alpha", 0.05, 0.3)
    return hp


# node2vec (unsupervised): walk settings, p, q and learning rate; the epoch is chosen on validation as always.
NODE2VEC_DEFAULTS = dict(walk_length=80, context_size=10, walks_per_node=10, p=1.0, q=1.0, lr=0.01)
PQ = [0.25, 0.5, 1.0, 2.0, 4.0]


def suggest_node2vec(trial) -> dict:
    return {"walk_length": trial.suggest_categorical("walk_length", [20, 40, 80]),
            "context_size": trial.suggest_categorical("context_size", [5, 10]),
            # capped at the default (10): no trial may cost more per epoch than the thesis setting (laptop budget)
            "walks_per_node": trial.suggest_categorical("walks_per_node", [5, 10]),
            "p": trial.suggest_categorical("p", PQ), "q": trial.suggest_categorical("q", PQ),
            "lr": trial.suggest_float("lr", 1e-3, 0.1, log=True)}


def defaults(name: str) -> dict:
    """The paper-default configuration in the same keys as ``suggest`` (enqueued as trial 0)."""
    if name == "node2vec":
        return dict(NODE2VEC_DEFAULTS)
    return {**SUPERVISED[name][1], **COMMON_DEFAULTS}


def tuned_path(scheme: str, quick: bool = False) -> Path:
    return repo_root() / "configs" / "tuned" / f"cora_{scheme}{'_quick' if quick else ''}.yaml"


def load_tuned(scheme: str, quick: bool = False) -> dict[str, dict]:
    """{model: hyperparameters} from configs/tuned/cora_<scheme>.yaml (empty if not tuned yet)."""
    p = tuned_path(scheme, quick)
    if not p.exists():
        return {}
    return {m: v["params"] for m, v in (yaml.safe_load(p.read_text()) or {}).get("models", {}).items()}
