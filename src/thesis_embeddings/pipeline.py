"""The Cora pipeline under the fair protocol: one seed, one or more split schemes -> result rows.

Every method sees the masks from ``make_splits``; anything chosen (epochs, early stopping) is chosen on validation;
test is scored once per run. Unsupervised embeddings are trained once per seed and evaluated on every scheme.
"""
from __future__ import annotations

import json
import time

import numpy as np

from thesis_embeddings.evaluate import evaluate_embeddings
from thesis_embeddings.features import train_neighbor_label_distribution
from thesis_embeddings.label_methods import correct_and_smooth, label_propagation
from thesis_embeddings.models import (SUPERVISED, dgi_snapshots, graphsage_unsup_rw_snapshots, graphsage_unsup_snapshots,
                                      node2vec_snapshots, select_on_val, train_supervised)
from thesis_embeddings.splits import make_splits
from thesis_embeddings.utils import set_seed

METHODS = ["bow", "bow_trainnbr_labels", "node2vec", "graphsage_unsup", "graphsage_sup",
           "label_propagation", "correct_and_smooth", "mlp", "sgc", "gcn", "gat", "appnp",
           "graphsage_unsup_rw", "graphsage_unsup_rw_sampled", "dgi"]
TUNED = [f"{m}_tuned" for m in SUPERVISED] + ["node2vec_tuned"]          # same models with configs/tuned/cora_<scheme>.yaml (3.2)


def run_cora(data, seed: int, schemes: list[str], methods: list[str] = METHODS, n2v_epochs: int = 40,
             log=print, tuned: dict[str, dict[str, dict]] | None = None) -> list[dict]:
    """Return rows with keys method, classifier, split_scheme, seed, metric, value, runtime_s, params."""
    y = data.y.cpu().numpy()
    num_classes = int(y.max()) + 1
    rows: list[dict] = []

    def emit(method, scheme, classifier, val, test, runtime, params):
        for metric, value in (("val_accuracy", val), ("accuracy", test)):
            rows.append({"method": method, "classifier": classifier, "split_scheme": scheme, "seed": seed,
                         "metric": metric, "value": round(float(value), 6), "runtime_s": round(runtime, 3),
                         "params": params})

    def classify(method, scheme, X, masks, params, embed_time=0.0):
        for r in evaluate_embeddings(X, y, masks, seed):
            emit(method, scheme, r["classifier"], r["val_accuracy"], r["accuracy"], r["runtime_s"],
                 {**params, "embed_time_s": round(embed_time, 2)})

    snaps, times = {}, {}
    for name, fn in (("node2vec", lambda: node2vec_snapshots(data, seed, epochs=n2v_epochs)),
                     ("graphsage_unsup", lambda: graphsage_unsup_snapshots(data, seed)),
                     ("graphsage_unsup_rw", lambda: graphsage_unsup_rw_snapshots(data, seed)),
                     ("graphsage_unsup_rw_sampled",     # ~27 updates per epoch: fewer epochs, a snapshot every epoch
                      lambda: graphsage_unsup_rw_snapshots(data, seed, epochs=30, eval_every=1, sampled=True)),
                     ("dgi", lambda: dgi_snapshots(data, seed))):
        if name in methods:
            t0 = time.perf_counter()
            snaps[name] = fn()
            times[name] = time.perf_counter() - t0
            log(f"  seed {seed}: {name} trained in {times[name]:.0f}s")

    n2v_tuned_cache = {}                    # one training per distinct tuned config (shared across schemes)
    for scheme in schemes:
        masks = make_splits(data, seed, scheme)
        set_seed(seed)
        if "bow" in methods:
            classify("bow", scheme, data.x.numpy(), masks, {})
        if "bow_trainnbr_labels" in methods:
            nbr = train_neighbor_label_distribution(data.edge_index, data.y, masks["train"], num_classes).numpy()
            classify("bow_trainnbr_labels", scheme, np.hstack([data.x.numpy(), nbr]), masks, {})
        if "node2vec_tuned" in methods:     # tuned walk settings differ per scheme, so train per scheme
            hp = ((tuned or {}).get(scheme) or {}).get("node2vec")
            if hp is None:
                raise ValueError(f"no tuned config for node2vec on {scheme}: run scripts/tune.py --models node2vec")
            key = json.dumps(hp, sort_keys=True)
            if key not in n2v_tuned_cache:
                t0 = time.perf_counter()
                n2v_tuned_cache[key] = (node2vec_snapshots(data, seed, epochs=n2v_epochs, params=hp),
                                        time.perf_counter() - t0)
                log(f"  seed {seed}: node2vec_tuned trained in {n2v_tuned_cache[key][1]:.0f}s")
            tuned_snaps, t_emb = n2v_tuned_cache[key]
            epoch, X, curve = select_on_val(tuned_snaps, y, masks)
            classify("node2vec_tuned", scheme, X, masks, {"selected_epoch": epoch, "max_epochs": max(tuned_snaps),
                                                         "hyperparameters": hp,
                                                         "val_curve_lr": {str(k): round(v, 4) for k, v in curve.items()}},
                     embed_time=t_emb)
            set_seed(seed)
        for name in snaps:
            epoch, X, curve = select_on_val(snaps[name], y, masks)
            classify(name, scheme, X, masks, {"selected_epoch": epoch, "max_epochs": max(snaps[name]),
                                              "val_curve_lr": {str(k): round(v, 4) for k, v in curve.items()}},
                     embed_time=times[name])
        for name in (m for m in SUPERVISED if m in methods):
            t0 = time.perf_counter()
            r = train_supervised(name, data, masks, seed)
            emit(name, scheme, "(end-to-end)", r["val_accuracy"], r["accuracy"], time.perf_counter() - t0,
                 {"selected_epoch": r["selected_epoch"], "epochs_run": r["epochs_run"], "model": SUPERVISED[name][0]})
        for name in (m for m in SUPERVISED if f"{m}_tuned" in methods):
            hp = ((tuned or {}).get(scheme) or {}).get(name)
            if hp is None:
                raise ValueError(f"no tuned config for {name} on {scheme}: run scripts/tune.py first")
            t0 = time.perf_counter()
            r = train_supervised(name, data, masks, seed, hp)
            emit(f"{name}_tuned", scheme, "(end-to-end)", r["val_accuracy"], r["accuracy"], time.perf_counter() - t0,
                 {"selected_epoch": r["selected_epoch"], "epochs_run": r["epochs_run"], "hyperparameters": hp})
        if "label_propagation" in methods:
            t0 = time.perf_counter()
            pred = label_propagation(data.edge_index, data.y, masks["train"]).numpy()
            emit("label_propagation", scheme, "(none)", (pred == y)[masks["val"].numpy()].mean(),
                 (pred == y)[masks["test"].numpy()].mean(), time.perf_counter() - t0, {})
        if "correct_and_smooth" in methods:
            t0 = time.perf_counter()
            _, pred = correct_and_smooth(data.x.numpy(), data.edge_index, data.y, masks["train"])
            pred = pred.numpy()
            emit("correct_and_smooth", scheme, "Logistic Regression + C&S", (pred == y)[masks["val"].numpy()].mean(),
                 (pred == y)[masks["test"].numpy()].mean(), time.perf_counter() - t0, {})
        log(f"  seed {seed}: {scheme} done")
    return rows
