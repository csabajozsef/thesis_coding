"""Same seed -> same embeddings. With >1 torch CPU thread, full-batch GraphSAGE was not bit-reproducible
(multi-threaded scatter-add sums in a varying order), so the scripts run torch with 1 thread."""
import numpy as np
import torch
from torch_geometric.datasets import KarateClub

from thesis_embeddings.models import graphsage_unsup_snapshots


def test_graphsage_training_is_reproducible_with_one_thread():
    data = KarateClub()[0]
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        a = graphsage_unsup_snapshots(data, seed=0, epochs=20, eval_every=20)[20]
        b = graphsage_unsup_snapshots(data, seed=0, epochs=20, eval_every=20)[20]
    finally:
        torch.set_num_threads(old)
    assert np.array_equal(a, b)
