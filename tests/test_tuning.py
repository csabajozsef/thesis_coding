"""Roadmap 3.2: every search space yields valid hyperparameters, and trial 0 (the default) is exactly the default."""
import optuna
import pytest
import torch
from torch_geometric.datasets import KarateClub

from thesis_embeddings.models import SUPERVISED, hyperparameters, train_supervised
from thesis_embeddings.tuning import defaults, suggest


@pytest.mark.parametrize("name", list(SUPERVISED))
def test_search_space_trains(name):
    data = KarateClub()[0]
    masks = {k: torch.zeros(data.num_nodes, dtype=torch.bool) for k in ("train", "val", "test")}
    masks["train"][:12], masks["val"][12:22], masks["test"][22:] = True, True, True
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=0))
    study.enqueue_trial(defaults(name))
    for _ in range(3):
        trial = study.ask()
        hp = suggest(trial, name)
        assert set(hp) <= set(hyperparameters(name))              # no unknown keys
        r = train_supervised(name, data, masks, seed=0, hp=hp, max_epochs=2, patience=1)
        study.tell(trial, r["val_accuracy"])
    assert study.trials[0].params == defaults(name)              # trial 0 is the paper default


def test_unknown_hyperparameter_is_an_error():
    with pytest.raises(ValueError):
        hyperparameters("gcn", {"hiden": 32})


def test_node2vec_search_space_includes_default_and_never_exceeds_its_cost():
    from thesis_embeddings.tuning import NODE2VEC_DEFAULTS, suggest_node2vec
    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=0))
    study.enqueue_trial(NODE2VEC_DEFAULTS)
    first = suggest_node2vec(study.ask())
    assert first == NODE2VEC_DEFAULTS
    for _ in range(50):
        hp = suggest_node2vec(study.ask())
        assert hp["walks_per_node"] * hp["walk_length"] <= NODE2VEC_DEFAULTS["walks_per_node"] * NODE2VEC_DEFAULTS["walk_length"]
