"""Node features built from the graph. Anything computed from labels may only use *training* labels (CLAUDE.md)."""
from __future__ import annotations

import torch
from torch import Tensor


def train_neighbor_label_distribution(edge_index: Tensor, y: Tensor, train_mask: Tensor, num_classes: int,
                                      normalize: bool = True) -> Tensor:
    """For every node, the class distribution of its neighbours that are training nodes (roadmap 1.4).

    Replaces the thesis's leaky ``neighbor_labels_avg_m`` (mean *class id* of all neighbours, test nodes included).
    Labels of non-training nodes are treated as unknown: they never enter the computation, so changing them cannot
    change any feature. Returns a ``[num_nodes, num_classes]`` float tensor of counts, or of fractions when
    ``normalize`` (rows of nodes without training neighbours stay all-zero).
    """
    src, dst = edge_index
    keep = train_mask[src]                       # message from a neighbour only if that neighbour is a training node
    src, dst = src[keep], dst[keep]
    counts = torch.zeros(y.size(0), num_classes, dtype=torch.float)
    counts.index_add_(0, dst, torch.nn.functional.one_hot(y[src], num_classes).float())
    if normalize:
        total = counts.sum(dim=1, keepdim=True)
        counts = torch.where(total > 0, counts / total.clamp(min=1), counts)
    return counts
