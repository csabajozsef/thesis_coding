"""Evaluate node representations under the fair protocol: fit on train, report val, score test once."""
from __future__ import annotations

import time

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from torch import Tensor


def classifiers(seed: int, legacy: bool = False) -> dict:
    """The thesis's 7 classifiers with scikit-learn defaults, seeded where they are random.

    ``legacy=True`` returns them exactly as the thesis notebooks built them: only Random Forest had a random_state
    (42); the others relied on the global NumPy seed. Used by the legacy reproduction (roadmap 1.3).
    """
    if legacy:
        return {
            "Logistic Regression": LogisticRegression(max_iter=1000),
            "SVM": SVC(),
            "KNN": KNeighborsClassifier(),
            "Decision Tree": DecisionTreeClassifier(),
            "Random Forest": RandomForestClassifier(random_state=42),
            "Gradient Boosting": GradientBoostingClassifier(),
            "MLP": MLPClassifier(max_iter=500),
        }
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "SVM": SVC(),
        "KNN": KNeighborsClassifier(),
        "Decision Tree": DecisionTreeClassifier(random_state=seed),
        "Random Forest": RandomForestClassifier(random_state=seed),
        "Gradient Boosting": GradientBoostingClassifier(random_state=seed),
        "MLP": MLPClassifier(max_iter=500, random_state=seed),
    }


def _rows(split) -> np.ndarray:
    """Boolean mask -> node indices in index order; an index array is used as given (its order is kept)."""
    if isinstance(split, Tensor):
        split = split.cpu().numpy()
    split = np.asarray(split)
    return np.flatnonzero(split) if split.dtype == bool else split


def evaluate_embeddings(X: np.ndarray, y: np.ndarray, masks: dict, seed: int, only: list[str] | None = None,
                        legacy: bool = False) -> list[dict]:
    """The one evaluation function: fit each classifier on ``train``, score ``val`` (if given) and ``test``.

    ``masks`` holds boolean masks or index arrays for "train", "test" and optionally "val". Index arrays keep their
    order, which some classifiers (Random Forest bootstrap, MLP) are sensitive to; the legacy reproduction relies on
    that. No choice is made here, so reporting test alongside val is safe; callers select on ``val_accuracy`` only.
    Returns per classifier: accuracy, balanced_accuracy (test), val_accuracy (NaN without val), runtime_s.
    """
    tr, te = _rows(masks["train"]), _rows(masks["test"])
    va = _rows(masks["val"]) if "val" in masks else None
    out = []
    for name, clf in classifiers(seed, legacy=legacy).items():
        if only and name not in only:
            continue
        t0 = time.perf_counter()
        clf.fit(X[tr], y[tr])
        pred_te = clf.predict(X[te])
        out.append({"classifier": name,
                    "val_accuracy": accuracy_score(y[va], clf.predict(X[va])) if va is not None and len(va) else float("nan"),
                    "accuracy": accuracy_score(y[te], pred_te),
                    "balanced_accuracy": balanced_accuracy_score(y[te], pred_te),
                    "runtime_s": time.perf_counter() - t0})
    return out


def val_accuracy_lr(X: np.ndarray, y: np.ndarray, masks: dict[str, Tensor]) -> float:
    """Validation accuracy of logistic regression: the yardstick for choosing an embedding's training epoch."""
    tr, va = masks["train"].cpu().numpy(), masks["val"].cpu().numpy()
    return accuracy_score(y[va], LogisticRegression(max_iter=1000).fit(X[tr], y[tr]).predict(X[va]))
