"""Canonical GLUE preprocessing (upstream evaluation/workflow/scripts/run_GLUE.py), fitted on training cells only.

Source files (read-only): the canonical SHARE-seq files next to the canonical graph.
  RNA : normalize_total (target = median training-cell total over all genes) -> HVG subset -> log1p
        -> scale(max_value=10; training mean / SD with ddof=1, SD 0 -> 1; upper clip only, as scanpy 1.8.2 in the
        thesis env) -> PCA(100, svd_solver="auto", random_state=0) fit on training cells; validation projected.
  ATAC: scglue.data.lsi(n_components=100, use_highly_variable=False, n_iter=15) re-implemented as fit/transform:
        Seurat TF-IDF with training IDF (N_train / training column sum; 0 where the column sum is 0) -> l1 normalize
        -> log1p(x * 1e4) -> randomized_svd(n_iter=15, random_state=0) on training cells; validation projected by
        X_norm @ V^T / S; then per-cell standardization (ddof=1) exactly as upstream.
  atac.var["highly_variable"] = peak is a graph node.
Test cells are dropped on load and never touched.
Usage: python -m thesis_exp.pairprecision.canonical_prep
"""
import json
import time

import anndata as ad
import networkx as nx
import numpy as np
import scipy.sparse as sp
import sklearn.utils.extmath
from sklearn.decomposition import PCA
from sklearn.preprocessing import normalize

from . import data as D

PREP = D.GRAPH.parent  # .../shareseq_ma2020/data
RNA_SRC, ATAC_SRC = PREP / "rna_prepared.h5ad", PREP / "atac_prepared.h5ad"
ALT_DIM = 100


def rna_rep(rna, train):
    X = sp.csr_matrix(rna.X, dtype=np.float64)
    total = np.asarray(X.sum(axis=1)).ravel()
    target = float(np.median(total[train][total[train] > 0]))
    hv = rna.var["highly_variable"].to_numpy()
    Xn = sp.diags(target / np.maximum(total, 1e-12)) @ X[:, hv]
    Xn = np.log1p(Xn.toarray())
    mean = Xn[train].mean(axis=0)
    sd = Xn[train].std(axis=0, ddof=1)
    sd[sd == 0] = 1
    Z = (Xn - mean) / sd
    Z[Z > 10] = 10
    pca = PCA(n_components=ALT_DIM, svd_solver="auto", random_state=0).fit(Z[train])
    return pca.transform(Z).astype(np.float32), dict(target_sum=target, mean=mean, sd=sd, components=pca.components_,
                                                     pca_mean=pca.mean_, svd_solver_used=getattr(pca, "_fit_svd_solver", None))


def atac_rep(atac, train):
    X = sp.csr_matrix(atac.X, dtype=np.float64)
    col = np.asarray(X[train].sum(axis=0)).ravel()
    idf = np.divide(train.sum(), col, out=np.zeros_like(col), where=col > 0)
    row = np.asarray(X.sum(axis=1)).ravel()
    tf = sp.diags(1 / np.maximum(row, 1e-12)) @ X
    Xn = normalize(tf @ sp.diags(idf), norm="l1")
    Xn.data = np.log1p(Xn.data * 1e4)
    U, S, Vt = sklearn.utils.extmath.randomized_svd(Xn[train], ALT_DIM, n_iter=15, random_state=0)
    proj = np.asarray(Xn @ Vt.T) / S
    if not np.allclose(proj[train], U, atol=1e-4):
        raise RuntimeError("LSI projection does not reproduce the training SVD")
    proj = proj - proj.mean(axis=1, keepdims=True)
    proj = proj / proj.std(axis=1, ddof=1, keepdims=True)
    return proj.astype(np.float32), dict(idf=idf, singular=S, basis=Vt, zero_idf_peaks=int((col == 0).sum()))


def main():
    t0 = time.time()
    split = D.read_split().set_index("cell_id")
    keep = split.index[split.partition.isin(["train", "validation"])]
    graph = nx.read_graphml(D.GRAPH)
    gcounts = D.verify_graph(graph)
    out = D.cache_dir()
    out.mkdir(parents=True, exist_ok=True)
    record = dict(sources={str(p): D.sha256_file(p) for p in (RNA_SRC, ATAC_SRC, D.GRAPH, D.SPLIT)}, graph=gcounts)
    for mod, src, fn in (("rna", RNA_SRC, rna_rep), ("atac", ATAC_SRC, atac_rep)):
        a = ad.read_h5ad(src)
        a = a[a.obs_names.isin(keep)].copy()  # test cells dropped here
        part = split.loc[a.obs_names, "partition"].to_numpy()
        train = part == "train"
        if mod == "atac":
            a.var["highly_variable"] = [graph.has_node(v) for v in a.var_names]
        rep, params = fn(a, train)
        hv = a.var["highly_variable"].to_numpy()
        b = ad.AnnData(sp.csr_matrix(a.X[:, hv], dtype=np.float32),
                       obs=dict(cell_id=a.obs_names.to_numpy(), partition=part),
                       var=a.var.loc[hv, ["highly_variable"]].copy())
        b.obs_names = a.obs_names.to_numpy()
        b.obsm[D.REPS[mod]] = rep
        dst = out / f"{mod}_canonical.h5ad"
        tmp = dst.with_suffix(".tmp.h5ad")
        b.write_h5ad(tmp, compression="gzip")
        tmp.rename(dst)
        np.savez_compressed(out / f"{mod}_canonical_fit.npz",
                            **{k: v for k, v in params.items() if isinstance(v, np.ndarray)})
        record[mod] = dict(path=str(dst), sha256=D.sha256_file(dst), shape=list(b.shape),
                           n_train=int(train.sum()), n_validation=int((~train).sum()),
                           **{k: v for k, v in params.items() if not isinstance(v, np.ndarray)})
    record["seconds"] = time.time() - t0
    (out / "canonical_prep.json").write_text(json.dumps(record, indent=1, default=str))
    print(json.dumps(record, indent=1, default=str))


if __name__ == "__main__":
    main()
