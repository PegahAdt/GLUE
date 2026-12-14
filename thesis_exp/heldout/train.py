"""Train one GCN-GLUE model (unpaired, training cells only) on the full or fold-reduced PBMC guidance graph.

Mirrors upstream evaluation/workflow/scripts/run_GLUE.py (pretrain -> balancing weights -> fine-tune) with the
thesis PBMC hyperparameters (experiments/pbmc/gcn_comparison/config.json), except that PCA/LSI are fitted on
training cells and validation cells are projected (see preprocess.py).

Usage: python train.py CONFIG.json
Config keys: run_name, graph, pairs_csv, fold (null = full graph), seed, max_epochs (null = scglue AUTO),
max_train_cells (null = all), out_root, hyper {...}.
Outputs in <out_root>/<run_name>/: resolved_config.json (+sha256), feature_loc.npz, val_embeddings.npz,
model.dill, receipt.json, train.log, val_metrics.json
"""
import argparse
import json
import logging
import pathlib
import re
import sys
import time

import anndata as ad
import networkx as nx
import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import common  # noqa: E402
import evaluate  # noqa: E402
import preprocess  # noqa: E402

import scglue  # noqa: E402

DEFAULT_HYPER = {
    "latent_dim": 50, "h_depth": 2, "h_dim": 256, "dropout": 0.2,
    "lam_graph": 0.02, "lam_align": 0.05, "lr": 2e-3,
    "neg_samples": 10, "val_split": 0.1, "data_batch_size": 128,
    "alt_dim": 100, "balance_res": 1.0, "balance_cutoff": 0.5, "balance_power": 4.0,
    "require_converge": True,
}


def fold_graph(graph: nx.DiGraph, pairs: pd.DataFrame, fold):
    """Remove both directions of every relationship in ``fold``; vertices and self-loops are kept."""
    g = graph.copy()
    if fold is None:
        return g, 0
    n = 0
    for gene, peak in pairs.loc[pairs["fold"] == fold, ["gene", "peak"]].itertuples(index=False):
        for u, v in ((gene, peak), (peak, gene)):
            if g.has_edge(u, v):
                g.remove_edge(u, v)
                n += 1
    return g, n


class EpochCapture(logging.Handler):
    def __init__(self):
        super().__init__()
        self.epochs, self.restored = [], []

    def emit(self, record):
        msg = record.getMessage()
        m = re.search(r"\[Epoch (\d+)\]", msg)
        if m:
            self.epochs.append(int(m.group(1)))
        m = re.search(r'Restoring checkpoint "(\d+)"', msg)
        if m:
            self.restored.append(int(m.group(1)))


def load_cells(cfg, inputs):
    split = pd.read_csv(common.HERE / "split_pbmc.csv")
    train_ids = split.loc[split["partition"] == "train", "cell_id"].to_numpy()
    val_ids = split.loc[split["partition"] == "val", "cell_id"].to_numpy()
    if cfg.get("max_train_cells"):
        rng = np.random.default_rng(0)
        train_ids = np.sort(rng.choice(train_ids, cfg["max_train_cells"], replace=False))
    rna = ad.read_h5ad(inputs["rna"])
    atac = ad.read_h5ad(inputs["atac"])
    return rna, atac, train_ids, val_ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config", type=pathlib.Path)
    args = ap.parse_args()
    start, t0 = common.now(), time.time()
    cfg = common.load_json(args.config)
    hyper = {**DEFAULT_HYPER, **cfg.get("hyper", {})}
    cfg["hyper"] = hyper
    inputs = common.inputs()["pbmc"]
    cfg.setdefault("graph", inputs["graph"])
    cfg.setdefault("pairs_csv", str(common.HERE / "data" / "pairs_pbmc.csv"))
    cfg.setdefault("fold", None)
    out = pathlib.Path(cfg.get("out_root", common.OUT / "runs")) / cfg["run_name"]
    out.mkdir(parents=True, exist_ok=True)
    cfg_hash = common.sha256_obj(cfg)
    with open(out / "resolved_config.json", "w") as f:
        json.dump(cfg, f, indent=1)
    (out / "resolved_config.sha256").write_text(cfg_hash + "\n")

    cap = EpochCapture()
    fh = logging.FileHandler(out / "train.log")
    fh.setFormatter(logging.Formatter("%(asctime)s %(name)s %(levelname)s %(message)s"))
    for h in (cap, fh):
        logging.getLogger().addHandler(h)  # scglue loggers are named per class and propagate to root
    scglue.config.PRINT_LOSS_INTERVAL = 1
    scglue.config.ALLOW_TRAINING_INTERRUPTION = not hyper["require_converge"]

    # ---- graph
    graph0 = nx.read_graphml(cfg["graph"])
    pairs = pd.read_csv(cfg["pairs_csv"])
    graph, n_removed = fold_graph(graph0, pairs, cfg["fold"])
    vertices = sorted(graph0.nodes)

    # ---- cells (unpaired: training cells only, distinct obs_names per modality, no labels)
    rna_all, atac_all, train_ids, val_ids = load_cells(cfg, inputs)
    rna, atac = rna_all[train_ids].copy(), atac_all[train_ids].copy()
    rna_val, atac_val = rna_all[val_ids].copy(), atac_all[val_ids].copy()
    del rna_all, atac_all
    for a, s in ((rna, "_RNA"), (atac, "_ATAC"), (rna_val, "_RNA"), (atac_val, "_ATAC")):
        a.obs_names = [x + s for x in a.obs_names]
        a.obs = a.obs[[]]
    atac = atac[np.random.default_rng(cfg["seed"] + 12345).permutation(atac.n_obs)].copy()

    atac.var["highly_variable"] = [graph0.has_node(x) for x in atac.var_names]
    atac_val.var["highly_variable"] = atac.var["highly_variable"].to_numpy()
    hvg = rna.var["highly_variable"].to_numpy()
    pca = preprocess.RnaPCA(n_comps=hyper["alt_dim"])
    rna.obsm["X_pca"] = pca.fit_transform(rna.X[:, hvg], rna.X)
    rna_val.obsm["X_pca"] = pca.transform(rna_val.X[:, hvg], rna_val.X)
    lsi = preprocess.AtacLSI(n_components=hyper["alt_dim"], n_iter=15)
    atac.obsm["X_lsi"] = lsi.fit_transform(atac.X)
    atac_val.obsm["X_lsi"] = lsi.transform(atac_val.X)

    scglue.models.configure_dataset(rna, "NB", use_highly_variable=True, use_rep="X_pca")
    scglue.models.configure_dataset(atac, "NB", use_highly_variable=True, use_rep="X_lsi")
    model_kw = dict(latent_dim=hyper["latent_dim"], h_depth=hyper["h_depth"], h_dim=hyper["h_dim"],
                    dropout=hyper["dropout"], random_seed=cfg["seed"])
    fit_kw = dict(neg_samples=hyper["neg_samples"],
                  val_split=hyper["val_split"], data_batch_size=hyper["data_batch_size"])
    if cfg.get("max_epochs"):
        fit_kw["max_epochs"] = cfg["max_epochs"]

    glue = scglue.models.SCGLUEModel({"rna": rna, "atac": atac}, vertices, **model_kw)
    glue.compile(lam_graph=hyper["lam_graph"], lam_align=hyper["lam_align"], lr=hyper["lr"])
    glue.fit({"rna": rna, "atac": atac}, graph, align_burnin=np.inf, safe_burnin=False,
             directory=out / "pretrain", **fit_kw)
    pre_epochs, pre_restored = list(cap.epochs), list(cap.restored)
    glue.save(out / "pretrain" / "final.dill")

    rna.obsm["X_glue"] = glue.encode_data("rna", rna)
    atac.obsm["X_glue"] = glue.encode_data("atac", atac)
    scglue.data.estimate_balancing_weight(rna, atac, use_rep="X_glue", resolution=hyper["balance_res"],
                                          cutoff=hyper["balance_cutoff"], power=hyper["balance_power"])
    scglue.models.configure_dataset(rna, "NB", use_highly_variable=True, use_rep="X_pca",
                                    use_dsc_weight="balancing_weight")
    scglue.models.configure_dataset(atac, "NB", use_highly_variable=True, use_rep="X_lsi",
                                    use_dsc_weight="balancing_weight")
    glue = scglue.models.SCGLUEModel({"rna": rna, "atac": atac}, vertices, **model_kw)
    glue.adopt_pretrained_model(scglue.models.load_model(out / "pretrain" / "final.dill"))
    glue.compile(lam_graph=hyper["lam_graph"], lam_align=hyper["lam_align"], lr=hyper["lr"])
    n_ep, n_r = len(cap.epochs), len(cap.restored)
    glue.fit({"rna": rna, "atac": atac}, graph, directory=out / "fine-tune", **fit_kw)
    ft_epochs, ft_restored = cap.epochs[n_ep:], cap.restored[n_r:]
    glue.save(out / "model.dill")

    # Feature embedding means computed with the graph this model was trained on (held-out edges absent from A).
    v = glue.encode_graph(graph)
    np.savez_compressed(out / "feature_loc.npz", vertices=np.asarray(glue.vertices, dtype=str), loc=v.astype(np.float32))
    np.savez_compressed(out / "val_embeddings.npz",
                        rna=glue.encode_data("rna", rna_val), atac=glue.encode_data("atac", atac_val),
                        rna_uni=rna_val.obsm["X_pca"], atac_uni=atac_val.obsm["X_lsi"],
                        rna_ids=np.asarray(rna_val.obs_names, dtype=str), atac_ids=np.asarray(atac_val.obs_names, dtype=str))
    np.savez_compressed(out / "train_rna_latent.npz", latent=glue.encode_data("rna", rna),
                        ids=np.asarray(rna.obs_names, dtype=str))  # for the paired metacell baseline (full-graph models)
    for d in ("pretrain", "fine-tune"):
        for ck in (out / d).glob("checkpoint_*.pt"):
            ck.unlink()

    metrics = evaluate.evaluate_run(out, inputs)
    receipt = {
        **common.git_info(), "config_hash": cfg_hash, "config": str(args.config), "seed": cfg["seed"],
        "start": start, "end": common.now(), "wall_seconds": time.time() - t0, "hardware": common.hardware(),
        "n_train_cells": int(len(train_ids)), "n_val_cells": int(len(val_ids)),
        "fold": cfg["fold"], "graph": cfg["graph"], "directed_edges_removed": n_removed,
        "graph_nonself_edges": sum(1 for a, b in graph.edges() if a != b),
        "epochs_run": {"pretrain": max(pre_epochs, default=None), "finetune": max(ft_epochs, default=None)},
        "early_stopping_epoch": {"pretrain": pre_restored[-1] if pre_restored else None,
                                 "finetune": ft_restored[-1] if ft_restored else None},
        "validation_metrics": metrics,
        "artifacts": {k: str(out / k) for k in ("feature_loc.npz", "val_embeddings.npz", "model.dill",
                                                 "train.log", "resolved_config.json", "val_metrics.json")},
    }
    with open(out / "receipt.json", "w") as f:
        json.dump(receipt, f, indent=1, default=str)
    print(json.dumps(metrics, indent=1))


if __name__ == "__main__":
    main()
