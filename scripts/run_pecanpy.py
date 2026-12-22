"""Roadmap 3.5: PecanPy (PreComp, SparseOTF) vs this repo's node2vec pipeline, on the same graphs and walk settings.

    uv run python scripts/run_pecanpy.py            # ~55 min in macOS Low Power Mode (~25 min plugged in); needs the PecanPy env: uv sync --project envs/pecanpy
    uv run python scripts/run_pecanpy.py --quick    # Cora only, 2 repeats, 3 seeds -> *_quick files

Timing (results/pecanpy_timing.csv, every repeat; one thread everywhere): walk generation for 10 walks of length 80
per node, and one skip-gram epoch (gensim Word2Vec for PecanPy, PyG's Node2Vec loss for this repo), on Cora and ER
graphs (n = 3000) with average degree 5 and 20, at p = q = 1 and p = 0.5, q = 2. This repo's walks: PyG's sampler at p = q = 1,
the own walker (walks.py) otherwise.
Accuracy: PecanPy's reference embeddings (1 Word2Vec epoch) on Cora, 10 seeds x both splits, appended to
results/cora_runs.csv as node2vec_pecanpy_<mode> (fair protocol, same classifiers).
"""
import argparse
import os
import subprocess
import time

import numpy as np
import pandas as pd
import torch

from thesis_embeddings import training
from thesis_embeddings.config import load_config
from thesis_embeddings.evaluate import evaluate_embeddings
from thesis_embeddings.legacy_protocol import NODE2VEC_PARAMS
from thesis_embeddings.paths import data_dir, repo_root, results_dir
from thesis_embeddings.results import append_rows, git_commit, new_run_id
from thesis_embeddings.scaling import er_graph
from thesis_embeddings.splits import make_splits
from thesis_embeddings.summary import summarize, summary_markdown
from thesis_embeddings.utils import power_state, set_seed
from thesis_embeddings.walks import BiasedNode2Vec

PQ = [(1.0, 1.0), (0.5, 2.0)]


def write_edg(edge_index, path):
    e = edge_index[:, edge_index[0] < edge_index[1]].t().numpy()
    np.savetxt(path, e, fmt="%d", delimiter="\t")


def pecanpy(task, env, **kw):
    cmd = ["uv", "run", "--project", "envs/pecanpy", "python", "scripts/pecanpy_embed.py", task]
    for k, v in kw.items():
        cmd += [f"--{k.replace('_', '-')}"] + ([str(x) for x in v] if isinstance(v, list) else [str(v)])
    subprocess.run(cmd, cwd=repo_root(), env=env, check=True)


def time_ours(edge_index, n, p, q, repeats, warmup):
    """A bulk walks pass (10 x length 80 per node) and one real training epoch with PyG's loader, which generates
    its walks batch by batch inside the epoch (so the epoch includes walk time)."""
    model = BiasedNode2Vec(edge_index, num_nodes=n, **{**NODE2VEC_PARAMS, "p": p, "q": q})
    opt = torch.optim.SparseAdam(list(model.parameters()), lr=0.01)
    start = torch.arange(n).repeat(NODE2VEC_PARAMS["walks_per_node"])
    out = {"walks": [], "epoch_incl_walks": []}
    for r in range(warmup + repeats):
        t0 = time.perf_counter(); model.random_walk_fn(model.rowptr, model.col, start, model.walk_length, p, q)
        t_walk = time.perf_counter() - t0
        t0 = time.perf_counter()
        for pos, neg in model.loader(batch_size=128, shuffle=True, num_workers=0):
            opt.zero_grad(); model.loss(pos, neg).backward(); opt.step()
        t_epoch = time.perf_counter() - t0
        if r >= warmup:
            out["walks"].append(t_walk); out["epoch_incl_walks"].append(t_epoch)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--skip-timing", action="store_true")
    ap.add_argument("--skip-accuracy", action="store_true")
    args = ap.parse_args()
    cfg = load_config()
    torch.set_num_threads(1)
    sfx = "_quick" if args.quick else ""
    repeats, warmup = (2, 1) if args.quick else (5, 1)
    seeds = cfg["quick_seeds"] if args.quick else cfg["seeds"]
    run_id, commit = new_run_id(), git_commit()
    env = {**os.environ, "NUMBA_NUM_THREADS": "1", "PYTHONHASHSEED": "0", "OMP_NUM_THREADS": "1"}
    work = data_dir() / "pecanpy"; work.mkdir(parents=True, exist_ok=True)
    _, cora = training.load_dataset("Cora")
    graphs = {"cora": (cora.edge_index, cora.num_nodes)}
    if not args.quick:
        for c in (5, 20):           # n = 3000 keeps the run under an hour even in Low Power Mode
            graphs[f"er_n3000_c{c}"] = (er_graph(3000, c / 3000, seed=0), 3000)
    power = power_state()
    print(f"pecanpy comparison {run_id} at {commit}; power: {power}", flush=True)
    timing_csv = results_dir() / f"pecanpy_timing{sfx}.csv"
    if not args.skip_timing:
        for name, (ei, n) in graphs.items():
            edg = work / f"{name}.edg"; write_edg(ei, edg)
            for p, q in PQ:
                pecanpy("timing", env, edg=edg, graph=name, p=p, q=q, repeats=repeats, warmup=warmup,
                        csv=timing_csv, run_id=run_id, commit=commit, power=power)
                set_seed(0)
                t = time_ours(ei, n, p, q, repeats, warmup)
                tool = "pyg_uniform" if (p, q) == (1.0, 1.0) else "own_walker"
                rows = [{"run_id": run_id, "graph": name, "n": n, "num_edges": ei.size(1) // 2,
                         "tool": f"thesis_embeddings_{tool}", "p": p, "q": q, "phase": ph, "repeat": i,
                         "seconds": round(v, 5), "threads": 1, "power": power, "git_commit": commit}
                        for ph, vs in t.items() for i, v in enumerate(vs)]
                pd.DataFrame(rows).to_csv(timing_csv, mode="a", header=False, index=False)
                print(f"  {name} ours p={p} q={q}: walks {np.median(t['walks']):.2f}s  "
                      f"epoch incl. walks {np.median(t['epoch_incl_walks']):.2f}s", flush=True)
        raw = pd.read_csv(timing_csv)
        raw = raw[(raw.repeat >= 0) & (raw.run_id == raw.groupby(["graph", "tool", "p", "q", "phase"]).run_id.transform("max"))]
        summ = raw.groupby(["graph", "n", "num_edges", "tool", "p", "q", "phase"]).seconds.agg(
            median_s="median", q1_s=lambda s: s.quantile(0.25), q3_s=lambda s: s.quantile(0.75), repeats="size").reset_index()
        # Total for one epoch of each tool's real pipeline: PecanPy = preprocess + walks + Word2Vec epoch;
        # this repo = one loader epoch (walks generated inside it).
        per_rep = raw.pivot_table(index=["graph", "n", "num_edges", "tool", "p", "q", "repeat"], columns="phase",
                                  values="seconds").reset_index()
        per_rep["total_one_epoch"] = np.where(per_rep.tool.str.startswith("pecanpy"),
                                              per_rep[["preprocess", "walks", "skipgram_epoch"]].sum(axis=1, min_count=3),
                                              per_rep["epoch_incl_walks"])
        tot = per_rep.groupby(["graph", "n", "num_edges", "tool", "p", "q"]).total_one_epoch.agg(
            median_s="median", q1_s=lambda s: s.quantile(0.25), q3_s=lambda s: s.quantile(0.75), repeats="size").reset_index()
        summ = pd.concat([summ, tot.assign(phase="total_one_epoch")], ignore_index=True)
        summ["power"] = power
        summ.to_csv(results_dir() / f"pecanpy_timing_summary{sfx}.csv", index=False)
    if not args.skip_accuracy:
        edg = work / "cora.edg"; write_edg(cora.edge_index, edg)
        out_dir = work / f"emb{sfx}"
        pecanpy("embed", env, edg=edg, n=cora.num_nodes, seeds=seeds, out_dir=out_dir)
        y = cora.y.numpy()
        for mode in ("PreComp", "SparseOTF"):
            for seed in seeds:
                X = np.load(out_dir / f"{mode}_seed{seed}.npy")
                t_emb = float((out_dir / f"{mode}_seed{seed}.time").read_text())
                rows = []
                for scheme in cfg["split_schemes"]:
                    set_seed(seed)
                    masks = make_splits(cora, seed, scheme)
                    for r in evaluate_embeddings(X, y, masks, seed):
                        for metric, value in (("accuracy", r["accuracy"]), ("val_accuracy", r["val_accuracy"])):
                            rows.append({"run_id": run_id, "method": f"node2vec_pecanpy_{mode.lower()}",
                                         "classifier": r["classifier"], "dataset": "Cora", "split_scheme": scheme,
                                         "seed": seed, "metric": metric, "value": round(float(value), 6),
                                         "runtime_s": round(r["runtime_s"], 3), "git_commit": commit,
                                         "params": {"pecanpy": "2.0.9", "word2vec_epochs": 1, "walks_per_node": 10,
                                                    "walk_length": 80, "window": 10, "dim": 128, "p": 1.0, "q": 1.0,
                                                    "embed_time_s": round(t_emb, 2), "quick": args.quick}})
                append_rows(f"cora_runs{sfx}.csv", rows)
            print(f"  evaluated {mode}: seeds {seeds}", flush=True)
        summary = summarize(f"cora_runs{sfx}.csv", f"cora_summary{sfx}.csv")
        (results_dir() / f"cora_summary{sfx}.md").write_text(summary_markdown(
            summary, "Cora under the fair protocol" + (" (QUICK, not for reporting)" if args.quick else ""),
            f"results/cora_runs{sfx}.csv"))
    print("done", flush=True)


if __name__ == "__main__":
    main()
