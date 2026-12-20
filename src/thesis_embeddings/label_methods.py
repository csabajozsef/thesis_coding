"""Baselines that use training labels through the graph: label propagation and Correct & Smooth (roadmap 1.4).

Hyperparameters are fixed in advance (not tuned on test); fair tuning on validation comes in roadmap 3.2.
"""
from __future__ import annotations

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from torch import Tensor
from torch_geometric.nn.models import CorrectAndSmooth, LabelPropagation

LP_PARAMS = dict(num_layers=50, alpha=0.9)
CS_PARAMS = dict(num_correction_layers=50, correction_alpha=1.0, num_smoothing_layers=50, smoothing_alpha=0.8,
                 autoscale=True)


def label_propagation(edge_index: Tensor, y: Tensor, train_mask: Tensor) -> Tensor:
    """Spread one-hot training labels over the symmetric-normalised graph; returns predicted classes."""
    model = LabelPropagation(**LP_PARAMS)
    return model(y, edge_index, mask=train_mask).argmax(dim=-1)


def correct_and_smooth(x: np.ndarray, edge_index: Tensor, y: Tensor, train_mask: Tensor) -> tuple[Tensor, Tensor]:
    """Logistic regression on the node features (the base predictor), then C&S with training labels only.

    Returns (base predictions, C&S predictions), so the gain from the graph step is visible.
    """
    tr = train_mask.numpy()
    base = LogisticRegression(max_iter=1000).fit(x[tr], y.numpy()[tr])
    # predict_proba has one column per class *seen in training* (base.classes_); place them in a full
    # [num_nodes, num_classes] matrix so a class missing from the training nodes can't shift the columns.
    num_classes = int(y.max()) + 1
    y_soft = torch.zeros(x.shape[0], num_classes)
    y_soft[:, torch.as_tensor(base.classes_)] = torch.tensor(base.predict_proba(x), dtype=torch.float)
    cs = CorrectAndSmooth(**CS_PARAMS)
    y_train = y[train_mask]
    y_soft_cs = cs.correct(y_soft, y_train, train_mask, edge_index)
    y_soft_cs = cs.smooth(y_soft_cs, y_train, train_mask, edge_index)
    return y_soft.argmax(dim=-1), y_soft_cs.argmax(dim=-1)
