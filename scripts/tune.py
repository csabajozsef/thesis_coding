"""Roadmap 3.2: tune every supervised model on Cora with the same Optuna budget, on validation accuracy only.

For each split scheme, the masks of the tuning seed are used; each trial trains with that seed and reports the best
validation accuracy (early stopping as in the fair protocol). Test accuracy is never looked at.

    uv run python scripts/tune.py                 # all models, both schemes, 30 trials (~15-25 min)
    uv run python scripts/tune.py --quick         # 5 trials -> configs/tuned/*_quick.yaml (git-ignored)
    uv run python scripts/tune.py --models gcn --schemes public

Writes configs/tuned/cora_<scheme>.yaml (best configuration per model) and appends every trial to
results/tuning_trials.csv. Then evaluate on all seeds: scripts/run_cora.py --methods <model>_tuned ...
"""
import argparse
import json
import time

import optuna
import pandas as pd
import torch
import yaml

from thesis_embeddings import training
from thesis_embeddings.config import load_config
from thesis_embeddings.models import SUPERVISED, train_supervised
from thesis_embeddings.paths import results_dir
from thesis_embeddings.results import git_commit, new_run_id
from thesis_embeddings.splits import SCHEMES, make_splits
from thesis_embeddings.tuning import defaults, suggest, tuned_path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--models", nargs="+", choices=list(SUPERVISED), default=list(SUPERVISED))
    ap.add_argument("--schemes", nargs="+", choices=SCHEMES, help="default: split_schemes from the config")
    ap.add_argument("--quick", action="store_true", help="quick_trials; writes *_quick files")
    ap.add_argument("--threads", type=int, default=1, help="torch CPU threads; 1 = bit-reproducible")
    args = ap.parse_args()
    cfg = load_config(args.config)
    tcfg = cfg["tuning"]
    trials = tcfg["quick_trials" if args.quick else "trials"]
    seed = tcfg["seed"]
    schemes = args.schemes or cfg["split_schemes"]
    torch.set_num_threads(args.threads)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    _, data = training.load_dataset("Cora")
    run_id, commit = new_run_id(), git_commit()
    print(f"tuning run {run_id} at {commit}: models {args.models}, schemes {schemes}, {trials} trials, seed {seed}",
          flush=True)
    trials_csv = results_dir() / f"tuning_trials{'_quick' if args.quick else ''}.csv"
    for scheme in schemes:
        masks = make_splits(data, seed, scheme)
        out = tuned_path(scheme, args.quick)
        doc = yaml.safe_load(out.read_text()) if out.exists() else {}
        doc = doc or {}
        doc.update(dataset="Cora", split_scheme=scheme, objective="validation accuracy (test never used)")
        doc.setdefault("models", {})
        for name in args.models:
            rows, t_model = [], time.perf_counter()

            def objective(trial):
                hp = suggest(trial, name)
                t0 = time.perf_counter()
                r = train_supervised(name, data, masks, seed, hp)
                rows.append({"run_id": run_id, "model": name, "dataset": "Cora", "split_scheme": scheme,
                             "tune_seed": seed, "trial": trial.number, "params": json.dumps(hp),
                             "val_accuracy": round(r["val_accuracy"], 6), "selected_epoch": r["selected_epoch"],
                             "runtime_s": round(time.perf_counter() - t0, 3), "git_commit": commit})
                return r["val_accuracy"]

            study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
            study.enqueue_trial(defaults(name))
            study.optimize(objective, n_trials=trials)
            best = study.best_trial          # ties: the earliest trial (the default config comes first)
            hp = rows[best.number]["params"]
            doc["models"][name] = {"params": json.loads(hp), "best_val_accuracy": round(best.value, 6),
                                   "default_val_accuracy": rows[0]["val_accuracy"], "trials": trials,
                                   "best_trial": best.number, "tune_seed": seed, "run_id": run_id,
                                   "git_commit": commit}
            pd.DataFrame(rows).to_csv(trials_csv, mode="a", header=not trials_csv.exists(), index=False)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(yaml.safe_dump(doc, sort_keys=False))
            print(f"  {scheme:16s} {name:14s} val {rows[0]['val_accuracy']:.4f} (default) -> {best.value:.4f} "
                  f"(trial {best.number})  {time.perf_counter() - t_model:5.0f}s", flush=True)
    print(f"wrote {trials_csv.relative_to(results_dir().parent)} and configs/tuned/", flush=True)


if __name__ == "__main__":
    main()
