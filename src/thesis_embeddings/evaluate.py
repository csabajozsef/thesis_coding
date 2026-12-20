"""Evaluate node representations under the fair protocol: fit on train, report val, score test once."""
from __future__ import annotations

import time

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from torch import Tensor


def classifiers(seed: int) -> dict:
    """The thesis's 7 classifiers with scikit-learn defaults, seeded where they are random."""
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "SVM": SVC(),
        "KNN": KNeighborsClassifier(),
        "Decision Tree": DecisionTreeClassifier(random_state=seed),
        "Random Forest": RandomForestClassifier(random_state=seed),
        "Gradient Boosting": GradientBoostingClassifier(random_state=seed),
        "MLP": MLPClassifier(max_iter=500, random_state=seed),
    }


def evaluate_embeddings(X: np.ndarray, y: np.ndarray, masks: dict[str, Tensor], seed: int,
                        only: list[str] | None = None) -> list[dict]:
    """Fit each classifier on the train mask; return validation and test accuracy and fit time.

    No choice is made here, so reporting test alongside val is safe; callers select on ``val_accuracy`` only.
    """
    tr, va, te = (masks[k].cpu().numpy() for k in ("train", "val", "test"))
    out = []
    for name, clf in classifiers(seed).items():
        if only and name not in only:
            continue
        t0 = time.perf_counter()
        clf.fit(X[tr], y[tr])
        out.append({"classifier": name,
                    "val_accuracy": accuracy_score(y[va], clf.predict(X[va])),
                    "accuracy": accuracy_score(y[te], clf.predict(X[te])),
                    "runtime_s": time.perf_counter() - t0})
    return out


def val_accuracy_lr(X: np.ndarray, y: np.ndarray, masks: dict[str, Tensor]) -> float:
    """Validation accuracy of logistic regression: the yardstick for choosing an embedding's training epoch."""
    tr, va = masks["train"].cpu().numpy(), masks["val"].cpu().numpy()
    return accuracy_score(y[va], LogisticRegression(max_iter=1000).fit(X[tr], y[tr]).predict(X[va]))
