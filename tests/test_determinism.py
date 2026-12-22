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


def test_dgi_snapshots_reproducible():
    """3.8: same seed, same DGI embeddings (one torch thread, as the scripts use)."""
    import numpy as np
    import torch
    from torch_geometric.data import Data
    from thesis_embeddings.models import dgi_snapshots
    torch.set_num_threads(1)
    g = torch.Generator().manual_seed(0)
    ei = torch.randint(0, 30, (2, 80), generator=g)
    data = Data(x=torch.rand(30, 12, generator=g), edge_index=torch.cat([ei, ei.flip(0)], 1), num_nodes=30)
    a, b = dgi_snapshots(data, 3, epochs=4, eval_every=2, hidden=8), dgi_snapshots(data, 3, epochs=4, eval_every=2, hidden=8)
    assert sorted(a) == [2, 4] and a[4].shape == (30, 8)
    assert all(np.array_equal(a[k], b[k]) for k in a)
