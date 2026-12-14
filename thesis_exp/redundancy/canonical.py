r"""
Canonical GLUE configuration (thesis-wide): GLUE's integration-benchmark
recipe, i.e. upstream ``evaluation/workflow/scripts/run_GLUE.py`` with
``evaluation/config/config.yaml`` values, with preprocessing fitted on
training cells only.

* ``prepare``: builds model inputs from the ``*_prepared.h5ad`` files next to
  the canonical graph (train + validation cells only; test cells are dropped
  before any computation).
* ``fit_canonical``: the two-stage pretrain -> balancing -> fine-tune
  procedure of ``run_GLUE.py`` (same seed in both stages).

Usage (preprocessing): python -m thesis_exp.redundancy.canonical --config CFG
"""

import argparse
import json
from pathlib import Path

import anndata as ad
import networkx as nx
import numpy as np
import pandas as pd
import scipy.sparse as sp
import sklearn.utils.extmath
from sklearn.decomposition import PCA
from sklearn.preprocessing import normalize

import scglue

from . import core

# run_GLUE.py arguments with config.yaml benchmark values
CANONICAL = dict(
    init=dict(latent_dim=50, h_depth=2, h_dim=256, dropout=0.2),
    compile=dict(lam_graph=0.02, lam_align=0.05, lr=2e-3),
    fit=dict(neg_samples=10, val_split=0.1, data_batch_size=128),
    pretrain_extra=dict(align_burnin=np.inf, safe_burnin=False),
    balance=dict(resolution=1.0, cutoff=0.5, power=4.0),
    preprocess=dict(rna="normalize_total(target=train median nnz total, all genes) -> HVG subset -> "
                        "log1p -> scale(max_value=10, ddof=1, train mean/sd) -> PCA(100, svd_solver=auto, "
                        "random_state=0) fit on train",
                    atac="lsi(n_components=100, use_highly_variable=False, n_iter=15, random_state=0): "
                         "Seurat TF-IDF with train IDF, l1, log1p(1e4 x), randomized SVD fit on train, "
                         "projection X V^T / S, row standardization (ddof=1)",
                    alt_dim=100, fitted_on="train"),
)


# ------------------------------------------------------------- preprocessing


def rna_pca(x: sp.spmatrix, hvg: np.ndarray, train: np.ndarray, dim: int = 100):
    x = sp.csr_matrix(x, dtype=np.float64)
    total = np.asarray(x.sum(axis=1)).ravel()
    t = total[train]
    target = float(np.median(t[t > 0]))  # scanpy normalize_total(target_sum=None)
    xn = sp.diags(target / np.where(total > 0, total, 1.0)) @ x
    xn = xn[:, hvg].toarray()
    np.log1p(xn, out=xn)
    mean = xn[train].mean(0)
    sd = xn[train].std(0, ddof=1)
    sd[sd == 0] = 1.0
    xn -= mean
    xn /= sd
    np.clip(xn, -10, 10, out=xn)
    pca = PCA(n_components=dim, svd_solver="auto", random_state=0).fit(xn[train])
    return pca.transform(xn).astype(np.float32), dict(target_sum=target, n_train=int(train.size))


def atac_lsi(x: sp.spmatrix, train: np.ndarray, dim: int = 100, n_iter: int = 15):
    x = sp.csr_matrix(x, dtype=np.float64)
    colsum = np.asarray(x[train].sum(axis=0)).ravel()
    idf = np.divide(train.size, colsum, out=np.zeros_like(colsum), where=colsum > 0)
    rowsum = np.asarray(x.sum(axis=1)).ravel()
    tf = sp.diags(1.0 / np.where(rowsum > 0, rowsum, 1.0)) @ x
    xt = normalize(tf @ sp.diags(idf), norm="l1")
    xt.data = np.log1p(xt.data * 1e4)
    _, s, vt = sklearn.utils.extmath.randomized_svd(xt[train], dim, n_iter=n_iter, random_state=0)
    z = np.asarray(xt @ vt.T) / s
    z -= z.mean(axis=1, keepdims=True)
    z /= z.std(axis=1, ddof=1, keepdims=True)
    return z.astype(np.float32), dict(n_train=int(train.size), n_peaks_used=int(x.shape[1]),
                                      n_zero_idf=int((colsum == 0).sum()))


def prepare(cfg) -> dict:
    out = Path(cfg["data"]["canonical_dir"])
    out.mkdir(parents=True, exist_ok=True)
    split = core.load_split(cfg)
    keep = split[split["partition"].isin(["train", "validation"])].reset_index(drop=True)
    graph = core.load_graph(cfg)
    info = {}
    for k, src in (("rna", cfg["data"]["rna_prepared"]), ("atac", cfg["data"]["atac_prepared"])):
        a = ad.read_h5ad(src)
        missing = set(keep["cell_id"]) - set(a.obs_names)
        if missing:
            raise RuntimeError(f"{len(missing)} split cells missing from {src}")
        a = a[keep["cell_id"].to_numpy()].copy()  # test cells dropped here
        train = np.flatnonzero(keep["partition"].to_numpy() == "train")
        if k == "rna":
            hvg = a.var["highly_variable"].to_numpy()
            rep, meta = rna_pca(a.X, hvg, train)
            a.obsm["X_pca"] = rep
        else:
            a.var["highly_variable"] = [graph.has_node(v) for v in a.var_names]
            rep, meta = atac_lsi(a.X, train)
            a.obsm["X_lsi"] = rep
        a.obs = pd.DataFrame({"partition": keep["partition"].to_numpy()},
                             index=pd.Index(keep[f"{k}_model_id"].to_numpy()))
        for field in ("uns", "obsp", "varp"):
            getattr(a, field).clear()
        a.write_h5ad(out / f"{k}.h5ad", compression="gzip")
        info[k] = dict(meta, n_obs=a.n_obs, n_vars=a.n_vars,
                       n_highly_variable=int(a.var["highly_variable"].sum()),
                       source=src, source_sha256=core.sha256_file(src),
                       output=str(out / f"{k}.h5ad"))
    (out / "PREPARED.json").write_text(json.dumps(info, indent=2))
    return info


# ------------------------------------------------------------------ training


def fit_canonical(adatas, graph, seed: int, directory: Path, init_overrides=None, fit_overrides=None):
    r"""Exact two-stage ``run_GLUE.py`` procedure; returns (model, resolved args)."""
    rna, atac = adatas["rna"], adatas["atac"]
    init = dict(CANONICAL["init"], **(init_overrides or {}))
    vertices = sorted(graph.nodes)
    extra = fit_overrides or {}  # only used by the smoke test (max_epochs)
    pre_fit = dict(CANONICAL["fit"], **CANONICAL["pretrain_extra"], **extra, directory=str(directory / "pretrain"))
    glue = scglue.models.SCGLUEModel(adatas, vertices, random_seed=seed, **init)
    glue.compile(**CANONICAL["compile"])
    glue.fit(adatas, graph, **pre_fit)
    pre_path = directory / "pretrain" / "final.dill"
    glue.save(pre_path)

    rna.obsm["X_glue"] = glue.encode_data("rna", rna)
    atac.obsm["X_glue"] = glue.encode_data("atac", atac)
    scglue.data.estimate_balancing_weight(rna, atac, use_rep="X_glue", **CANONICAL["balance"])
    for k, a in adatas.items():
        scglue.models.configure_dataset(a, "NB", use_highly_variable=True, use_rep=core.REPS[k],
                                        use_dsc_weight="balancing_weight")

    ft_fit = dict(CANONICAL["fit"], **extra, directory=str(directory / "fine-tune"))
    glue = scglue.models.SCGLUEModel(adatas, vertices, random_seed=seed, **init)
    glue.adopt_pretrained_model(scglue.models.load_model(pre_path))
    glue.compile(**CANONICAL["compile"])
    glue.fit(adatas, graph, **ft_fit)
    glue.save(directory / "fine-tune" / "final.dill")
    resolved = dict(init=dict(init, random_seed=seed, vertices=f"sorted(graph.nodes) n={len(vertices)}"),
                    compile=dict(CANONICAL["compile"], optim="RMSprop (scglue default)"),
                    pretrain_fit={k: (str(v) if isinstance(v, float) and np.isinf(v) else v)
                                  for k, v in pre_fit.items()},
                    balance=dict(CANONICAL["balance"], use_rep="X_glue"),
                    finetune_fit=ft_fit, stages_run=["pretrain", "balancing", "fine-tune"],
                    finetune_seed=seed,
                    edge_weight_sign="scglue 0.4.1 fit() has no edge_weight/edge_sign kwargs; it reads "
                                     "the 'weight'/'sign' edge attributes (same as run_GLUE's values)")
    return glue, resolved


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    a = p.parse_args()
    cfg = core.load_config(a.config)
    print(json.dumps(prepare(cfg), indent=2))


if __name__ == "__main__":
    main()
