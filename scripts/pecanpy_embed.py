"""Runs inside the separate PecanPy environment (envs/pecanpy, numpy < 2); called by scripts/run_pecanpy.py.
Does not import thesis_embeddings (that package needs NumPy 2).

    timing: per mode and repeat, a fresh PecanPy object; phases load / preprocess / walks / word2vec (1 epoch)
    embed:  one embedding per seed (PecanPy's reference setup: gensim skip-gram, 1 epoch), saved as .npy

Set NUMBA_NUM_THREADS=1 and PYTHONHASHSEED=0 in the environment (run_pecanpy.py does) for one-thread, reproducible runs.
"""
import argparse
import csv
import time
from pathlib import Path

import numpy as np
from gensim.models import Word2Vec
from pecanpy import pecanpy as n2v

MODES = {"PreComp": n2v.PreComp, "SparseOTF": n2v.SparseOTF}
WALK = dict(num_walks=10, walk_length=80)
W2V = dict(vector_size=128, window=10, sg=1, min_count=0, workers=1, epochs=1)


def load(mode, edg, p, q, seed):
    g = MODES[mode](p=p, q=q, workers=1, verbose=False, random_state=seed)
    g.read_edg(str(edg), weighted=False, directed=False)
    return g


def timing(args):
    out = Path(args.csv)
    new = not out.exists()
    with open(out, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["run_id", "graph", "n", "num_edges", "tool", "p", "q", "phase", "repeat",
                                           "seconds", "threads", "power", "git_commit"])
        if new:
            w.writeheader()
        for mode in args.modes:
            for r in range(-args.warmup, args.repeats):         # negative repeats = warm-up (incl. numba JIT)
                t0 = time.perf_counter(); g = load(mode, args.edg, args.p, args.q, 0); t_load = time.perf_counter() - t0
                t0 = time.perf_counter(); g.preprocess_transition_probs(); t_pre = time.perf_counter() - t0
                t0 = time.perf_counter(); walks = g.simulate_walks(**WALK); t_walk = time.perf_counter() - t0
                t0 = time.perf_counter(); Word2Vec(walks, seed=0, **W2V); t_w2v = time.perf_counter() - t0
                for phase, t in [("load", t_load), ("preprocess", t_pre), ("walks", t_walk), ("skipgram_epoch", t_w2v)]:
                    w.writerow({"run_id": args.run_id, "graph": args.graph, "n": g.num_nodes, "num_edges": g.num_edges // 2,
                                "tool": f"pecanpy_{mode}", "p": args.p, "q": args.q, "phase": phase, "repeat": r,
                                "seconds": round(t, 5), "threads": 1, "power": args.power, "git_commit": args.commit})
                print(f"  {args.graph} {mode} p={args.p} q={args.q} repeat {r}: walks {t_walk:.2f}s w2v {t_w2v:.2f}s",
                      flush=True)


def embed(args):
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    for mode in args.modes:
        for seed in args.seeds:
            g = load(mode, args.edg, args.p, args.q, seed)
            t0 = time.perf_counter()
            X = g.embed(dim=W2V["vector_size"], window_size=W2V["window"], epochs=W2V["epochs"], **WALK)
            order = np.argsort(np.array([int(v) for v in g.nodes]))          # rows back in node-id order
            assert len(order) == args.n, f"{len(order)} nodes in the edge list, expected {args.n}"
            np.save(out / f"{mode}_seed{seed}.npy", X[order])
            (out / f"{mode}_seed{seed}.time").write_text(f"{time.perf_counter() - t0:.4f}")
            print(f"  embedded {mode} seed {seed}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("task", choices=["timing", "embed"])
    ap.add_argument("--edg", required=True)
    ap.add_argument("--graph", default="graph")
    ap.add_argument("--n", type=int)
    ap.add_argument("--modes", nargs="+", default=list(MODES))
    ap.add_argument("--p", type=float, default=1.0)
    ap.add_argument("--q", type=float, default=1.0)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--csv")
    ap.add_argument("--out-dir")
    ap.add_argument("--run-id", default="")
    ap.add_argument("--commit", default="")
    ap.add_argument("--power", default="unknown")
    a = ap.parse_args()
    timing(a) if a.task == "timing" else embed(a)
