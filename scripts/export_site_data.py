"""Roadmap 4.1: export the data the GitHub Pages site reads (site/data/), plus Embedding Projector files.

    uv run python scripts/export_site_data.py                # ~20 min on battery (node2vec, 40 epochs, one seed)
    uv run python scripts/export_site_data.py --tables-only  # only re-export the results tables (seconds)

- cora_points.json: per node id, class, public-split membership, degree; per method (bag-of-words, node2vec,
  unsupervised GraphSAGE, DGI) its 2-D UMAP and t-SNE coordinates and whether logistic regression (trained on the
  public split's training nodes) classifies the node correctly. One seed (the first in configs/default.yaml).
  Planetoid stores Cora's classes as integers only, so classes are "class 0" ... "class 6".
- results_summary.json (Cora headline table), runtime.json, bfs_dfs.json, heterophily.json, property_map.json:
  straight copies of the summary CSVs in results/, as records. Nothing is recomputed. karate.json: Zachary's karate
  club (networkx) with a fixed spring layout, for the site's random-walk demo.
- projector/vectors.tsv + projector/metadata.tsv: node2vec embeddings for projector.tensorflow.org.
"""
import argparse
import json
import time

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
from torch_geometric.utils import degree

from thesis_embeddings import training
from thesis_embeddings.config import load_config
from thesis_embeddings.models import dgi_snapshots, graphsage_unsup_snapshots, node2vec_snapshots, select_on_val
from thesis_embeddings.paths import repo_root, results_dir
from thesis_embeddings.results import git_commit
from thesis_embeddings.splits import make_splits
from thesis_embeddings.summary import HEADLINE, SCHEME_LABELS, headline
from thesis_embeddings.utils import set_seed

SITE = repo_root() / "site" / "data"
EMBEDDINGS = {"bow": "Bag-of-words features (raw)", "node2vec": "node2vec", "graphsage_unsup": "GraphSAGE (unsupervised)",
              "dgi": "Deep Graph Infomax"}


def records(df: pd.DataFrame) -> list[dict]:
    return json.loads(df.to_json(orient="records", double_precision=6))


def export_tables(meta: dict) -> None:
    R = results_dir()
    cora = headline(pd.read_csv(R / "cora_summary.csv"))
    labels = {m: lab for m, (lab, _) in HEADLINE.items()}
    cora = cora.assign(label=cora.method.map(labels), split=cora.split_scheme.map(SCHEME_LABELS))
    tables = {
        "results_summary.json": {"cora": records(cora[["method", "label", "classifier", "split_scheme", "split", "mean",
                                                       "std", "n_seeds"]])},
        "runtime.json": {"summary": records(pd.read_csv(R / "runtime_summary.csv")),
                         "slopes": records(pd.read_csv(R / "runtime_slopes.csv"))},
        "bfs_dfs.json": {"summary": records(pd.read_csv(R / "bfs_dfs_summary.csv"))},
        "heterophily.json": {"summary": records(pd.read_csv(R / "heterophily_summary.csv"))},
        "property_map.json": {"summary": records(pd.read_csv(R / "property_map_summary.csv"))},
    }
    import networkx as nx                                   # the walk demo's graph: Zachary's karate club
    g = nx.karate_club_graph()
    pos = nx.spring_layout(g, seed=0)
    tables["karate.json"] = {"nodes": [{"id": v, "x": round(float(pos[v][0]), 4), "y": round(float(pos[v][1]), 4),
                                        "club": g.nodes[v]["club"]} for v in g.nodes],
                             "edges": [[int(a), int(b)] for a, b in g.edges()]}
    for name, body in tables.items():
        (SITE / name).write_text(json.dumps({"meta": meta, **body}, ensure_ascii=False), encoding="utf-8")
        print(f"wrote site/data/{name}")


def export_points(meta: dict, seed: int) -> None:
    _, data = training.load_dataset("Cora")
    y = data.y.numpy()
    masks = make_splits(data, seed, "public")
    split = np.full(data.num_nodes, "none", dtype=object)
    for k in ("train", "val", "test"):
        split[masks[k].numpy()] = k
    deg = degree(data.edge_index[0], data.num_nodes).long().numpy()
    emb, epochs = {"bow": data.x.numpy()}, {"bow": None}
    for name, fn in (("node2vec", lambda: node2vec_snapshots(data, seed)),
                     ("graphsage_unsup", lambda: graphsage_unsup_snapshots(data, seed)),
                     ("dgi", lambda: dgi_snapshots(data, seed))):
        t0 = time.perf_counter()
        snaps = fn()
        set_seed(seed)
        epochs[name], emb[name], _ = select_on_val(snaps, y, masks)
        print(f"  {name}: {time.perf_counter() - t0:.0f}s, epoch {epochs[name]} chosen on validation", flush=True)
    import umap                                                           # heavy import (numba): only here
    methods = {}
    tr, te = masks["train"].numpy(), masks["test"].numpy()
    for name, X in emb.items():
        pred = LogisticRegression(max_iter=1000).fit(X[tr], y[tr]).predict(X)
        u = umap.UMAP(n_components=2, random_state=seed, n_jobs=1).fit_transform(X)
        t = TSNE(n_components=2, random_state=seed, init="pca", perplexity=30).fit_transform(X)
        methods[name] = {"label": EMBEDDINGS[name], "epoch": epochs[name], "dim": int(X.shape[1]),
                         "test_accuracy": round(float((pred == y)[te].mean()), 4),
                         "correct": (pred == y).astype(int).tolist(),
                         "umap": np.round(u, 3).tolist(), "tsne": np.round(t, 3).tolist()}
        print(f"  projected {name}", flush=True)
    body = {"meta": {**meta, "seed": seed, "split": "public", "classifier": "Logistic Regression",
                     "class_names": [f"class {c}" for c in range(int(y.max()) + 1)]},
            "nodes": [{"id": i, "class": int(y[i]), "split": split[i], "degree": int(deg[i])}
                      for i in range(data.num_nodes)],
            "methods": methods}
    (SITE / "cora_points.json").write_text(json.dumps(body), encoding="utf-8")
    proj = SITE / "projector"
    proj.mkdir(exist_ok=True)
    np.savetxt(proj / "vectors.tsv", emb["node2vec"], delimiter="\t", fmt="%.5f")
    pd.DataFrame({"id": range(data.num_nodes), "class": [f"class {c}" for c in y], "split": split, "degree": deg}).to_csv(
        proj / "metadata.tsv", sep="\t", index=False)
    print("wrote site/data/cora_points.json and projector/vectors.tsv, metadata.tsv")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tables-only", action="store_true")
    ap.add_argument("--threads", type=int, default=1)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    SITE.mkdir(parents=True, exist_ok=True)
    meta = {"generated_by": "scripts/export_site_data.py", "git_commit": git_commit()}
    export_tables(meta)
    if not args.tables_only:
        export_points(meta, load_config()["seeds"][0])


if __name__ == "__main__":
    main()
