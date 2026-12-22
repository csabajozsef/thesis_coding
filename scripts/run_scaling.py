"""Roadmap 3.4: runtime scaling of node2vec and GraphSAGE on Erdős–Rényi graphs.

    uv run python scripts/run_scaling.py             # full grid (~45 min on a laptop CPU, 1 thread)
    uv run python scripts/run_scaling.py --quick     # 3 repeats, n <= 10^4 -> results/runtime_quick.csv
    uv run python scripts/run_scaling.py --summary-only

Appends one row per timed repeat to results/runtime.csv, then writes results/runtime_summary.csv (median, IQR) and
results/runtime_slopes.csv / .md (log-log slopes: is each phase linear in |V| at fixed average degree?).
"""
import argparse

import numpy as np
import pandas as pd
import torch

from thesis_embeddings.config import load_config
from thesis_embeddings.paths import results_dir
from thesis_embeddings.results import git_commit, new_run_id
from thesis_embeddings.scaling import PHASES, er_graph, loglog_slope, time_graphsage, time_node2vec
from thesis_embeddings.utils import power_state, set_seed

GROUP = ["experiment", "n", "avg_degree", "p", "num_edges", "phase"]


def grid(cfg, quick):
    s = cfg["scaling"]
    cap = s["quick_max_n"] if quick else float("inf")
    for c in s["fixed_degree"]["degrees"]:
        for n in s["fixed_degree"]["n"]:
            if n <= cap:
                yield "fixed_degree", n, c / n, n <= s["fixed_degree"]["node2vec_max_n"]
    n = s["fixed_n"]["n"]
    for c in s["fixed_n"]["degrees"]:
        yield "fixed_n", n, c / n, True
    for n in s["thesis_fixed_p"]["n"]:
        if n <= cap:
            yield "thesis_fixed_p", n, s["thesis_fixed_p"]["p"], True


def summarize(raw: pd.DataFrame, min_n: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    raw = raw[raw.run_id == raw.groupby(GROUP).run_id.transform("max")]          # latest run per cell
    g = raw.groupby(GROUP).seconds
    summ = pd.DataFrame({"median_s": g.median(), "q1_s": g.quantile(0.25), "q3_s": g.quantile(0.75),
                         "repeats": g.size()}).reset_index()
    rows = []
    for (exp, phase), d in summ.groupby(["experiment", "phase"]):
        keys = ["avg_degree"] if exp == "fixed_degree" else ([] if exp == "fixed_n" else ["p"])
        for key, dd in (d.groupby(keys) if keys else [(None, d)]):
            x_name = "num_edges" if exp == "fixed_n" else "n"
            fit = dd[dd.n >= min_n] if exp == "fixed_degree" else dd
            if len(fit) < 3:
                continue
            if exp == "fixed_degree":
                held = f"average degree {dd.avg_degree.iloc[0]:g}"
            elif exp == "fixed_n":
                held = f"n = {int(dd.n.iloc[0])}"
            else:
                held = f"p = {dd.p.iloc[0]:g}"
            rows.append({"experiment": exp, "phase": phase, "held_fixed": held,
                         "x": "|E|" if x_name == "num_edges" else "|V|",
                         "x_range": f"{int(fit[x_name].min())}–{int(fit[x_name].max())}",
                         "slope": round(loglog_slope(fit[x_name], fit.median_s), 2), "points": len(fit)})
    return summ, pd.DataFrame(rows)


def slopes_markdown(slopes: pd.DataFrame, source: str) -> str:
    lines = ["# Runtime scaling: log-log slopes", "",
             f"Generated from `{source}` by `scripts/run_scaling.py`. Slope k means time ~ x^k (median of repeats; "
             "1 = linear). Fixed-degree slopes use n >= the configured minimum.", "",
             "| Experiment | Held fixed | Phase | x | Range of x | Slope | Points |", "|---|---|---|---|---|---|---|"]
    for r in slopes.itertuples():
        lines.append(f"| {r.experiment} | {r.held_fixed} | {r.phase} | {r.x} | {r.x_range} | {r.slope:.2f} | {r.points} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--threads", type=int, default=1, help="fixed torch thread count (CLAUDE.md runtime rules)")
    ap.add_argument("--summary-only", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    s = cfg["scaling"]
    suffix = "_quick" if args.quick else ""
    raw_csv = results_dir() / f"runtime{suffix}.csv"
    if not args.summary_only:
        torch.set_num_threads(args.threads)
        repeats = s["quick_repeats" if args.quick else "repeats"]
        run_id, commit = new_run_id(), git_commit()
        power = power_state()
        print(f"scaling run {run_id} at {commit}: {repeats} repeats + {s['warmup']} warm-up, "
              f"{args.threads} thread(s)", flush=True)
        for exp, n, p, with_n2v in grid(cfg, args.quick):
            set_seed(s["seed"])
            ei = er_graph(n, p, seed=s["seed"])
            times = time_graphsage(ei, n, repeats, s["warmup"], s["feature_dim"])
            if with_n2v:
                times.update(time_node2vec(ei, n, repeats, s["warmup"]))
            rows = [{"run_id": run_id, "experiment": exp, "n": n, "avg_degree": round(ei.size(1) / n, 3) if exp != "fixed_degree" else round(p * n, 3),
                     "p": p, "num_edges": ei.size(1) // 2, "phase": phase, "repeat": i, "seconds": round(t, 5),
                     "torch_threads": args.threads, "power": power, "git_commit": commit}
                    for phase, ts in times.items() for i, t in enumerate(ts)]
            pd.DataFrame(rows).to_csv(raw_csv, mode="a", header=not raw_csv.exists(), index=False)
            med = {ph: np.median(ts) for ph, ts in times.items()}
            print(f"  {exp:15s} n={n:6d} |E|={ei.size(1) // 2:8d}  " +
                  "  ".join(f"{ph} {med[ph]:.3f}s" for ph in PHASES if ph in med), flush=True)
    summ, slopes = summarize(pd.read_csv(raw_csv), s["slope_min_n"])
    summ.to_csv(results_dir() / f"runtime_summary{suffix}.csv", index=False)
    slopes.to_csv(results_dir() / f"runtime_slopes{suffix}.csv", index=False)
    (results_dir() / f"runtime_slopes{suffix}.md").write_text(slopes_markdown(slopes, f"results/runtime{suffix}.csv"))
    print(f"wrote results/runtime_summary{suffix}.csv and runtime_slopes{suffix}.csv/.md", flush=True)


if __name__ == "__main__":
    main()
