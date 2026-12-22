"""Roadmap 3.4: the ER generator hits the requested average degree, and slope fitting recovers known exponents."""
import numpy as np

from thesis_embeddings.scaling import er_graph, loglog_slope, time_graphsage, time_node2vec


def test_er_graph_average_degree_and_symmetry():
    n, c = 5000, 10
    ei = er_graph(n, c / n, seed=0)
    assert abs(ei.size(1) / n - c) < 0.5                     # both directions stored: |E_directed| / n ~ c
    pairs = set(map(tuple, ei.t().tolist()))
    assert all((b, a) in pairs for a, b in list(pairs)[:1000])


def test_loglog_slope_recovers_exponent():
    x = np.array([1e2, 1e3, 1e4, 1e5])
    assert abs(loglog_slope(x, 3 * x) - 1) < 1e-9
    assert abs(loglog_slope(x, 0.5 * x ** 2) - 2) < 1e-9


def test_timers_return_one_value_per_repeat():
    ei = er_graph(200, 5 / 200, seed=0)
    t = {**time_graphsage(ei, 200, repeats=2, warmup=1, feature_dim=8), **time_node2vec(ei, 200, repeats=2, warmup=0)}
    assert all(len(v) == 2 and min(v) >= 0 for v in t.values())


def test_summary_and_slopes_for_every_experiment():
    import importlib.util, pathlib
    import pandas as pd
    spec = importlib.util.spec_from_file_location("run_scaling", pathlib.Path(__file__).parents[1] / "scripts" / "run_scaling.py")
    rs = importlib.util.module_from_spec(spec); spec.loader.exec_module(rs)
    rows = []
    for exp, keyname, keys in [("fixed_degree", "avg_degree", [5]), ("fixed_n", None, [None]), ("thesis_fixed_p", None, [None])]:
        for i, n in enumerate([1000, 3000, 10000]):
            for rep in range(3):
                rows.append({"run_id": "A", "experiment": exp, "n": n if exp != "fixed_n" else 3000,
                             "avg_degree": 5 if exp == "fixed_degree" else 2 * (i + 1), "p": 0.1 if exp == "thesis_fixed_p" else 5 / n,
                             "num_edges": 1000 * (i + 1), "phase": "sage_full_epoch", "seconds": 0.01 * (i + 1)})
    summ, slopes = rs.summarize(pd.DataFrame(rows), 1000)
    assert set(slopes.experiment) == {"fixed_degree", "fixed_n", "thesis_fixed_p"}
