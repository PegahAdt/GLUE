"""Step 2: per-relationship scores.

S_heldout     cosine(loc_gene, loc_peak) from the fold model that excluded the relationship, averaged over seeds
S_insample    same cosine from the full-graph model (official scglue regulatory score), averaged over seeds
distance      -|TSS distance|
metacell_corr Spearman across training-cell metacells (k-means, target size 30, on the seed-0 full model's RNA
              latent of training cells; counts summed per metacell from PAIRED cells, CPM-normalized). Paired baseline.
random        seeded uniform

Usage: python scores.py --runs-root DIR --prefix pbmc --pairs PAIRS.csv --seeds 0 1 2 --out SCORES.csv
Run directories expected: {prefix}_full_seed{s}, {prefix}_fold{f}_seed{s}.
"""
import argparse
import pathlib
import sys

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
import scipy.stats
from sklearn.cluster import KMeans

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import common  # noqa: E402


def load_loc(run_dir):
    z = np.load(pathlib.Path(run_dir) / "feature_loc.npz", allow_pickle=False)
    return pd.DataFrame(z["loc"], index=z["vertices"])


def cosine(loc: pd.DataFrame, genes, peaks):
    a = loc.loc[genes].to_numpy(np.float64)
    b = loc.loc[peaks].to_numpy(np.float64)
    return (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))


def metacell_corr(pairs, run_dir, inputs, target_size=30, seed=0):
    z = np.load(pathlib.Path(run_dir) / "train_rna_latent.npz", allow_pickle=False)
    ids = [x[: -len("_RNA")] for x in z["ids"]]
    lat = z["latent"]
    k = max(2, int(round(len(ids) / target_size)))
    lab = KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(lat)
    rna = ad.read_h5ad(inputs["rna"])
    atac = ad.read_h5ad(inputs["atac"])
    genes = sorted(set(pairs["gene"]))
    peaks = sorted(set(pairs["peak"]))
    M = sp.csr_matrix((np.ones(len(ids)), (lab, np.arange(len(ids)))), shape=(k, len(ids)))

    def agg(a, feats):
        X = sp.csr_matrix(a[ids].X)  # paired: the same training cells in both modalities
        tot = np.asarray((M @ X).sum(axis=1)).ravel()
        Xf = (M @ X[:, a.var_names.get_indexer(feats)]).toarray()
        return Xf / tot[:, None] * 1e6

    G = pd.DataFrame(agg(rna, genes), columns=genes)
    P = pd.DataFrame(agg(atac, peaks), columns=peaks)
    Gr = G.rank(axis=0).to_numpy()
    Pr = P.rank(axis=0).to_numpy()
    gi = pd.Index(genes).get_indexer(pairs["gene"])
    pi = pd.Index(peaks).get_indexer(pairs["peak"])

    def z_(X):
        s = X.std(axis=0)
        s[s == 0] = np.nan
        return (X - X.mean(axis=0)) / s

    Gz, Pz = z_(Gr), z_(Pr)
    return (Gz[:, gi] * Pz[:, pi]).mean(axis=0), k


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-root", type=pathlib.Path, required=True)
    ap.add_argument("--prefix", default="pbmc")
    ap.add_argument("--pairs", type=pathlib.Path, default=common.HERE / "data" / "pairs_pbmc.csv")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--no-metacell", action="store_true")
    args = ap.parse_args()
    pairs = pd.read_csv(args.pairs)
    out = pairs.copy()
    hs, ins = [], []
    for s in args.seeds:
        full = load_loc(args.runs_root / f"{args.prefix}_full_seed{s}")
        out[f"S_insample_seed{s}"] = cosine(full, pairs["gene"], pairs["peak"])
        h = np.full(len(pairs), np.nan)
        for f in range(args.k):
            m = (pairs["fold"] == f).to_numpy()
            loc = load_loc(args.runs_root / f"{args.prefix}_fold{f}_seed{s}")
            h[m] = cosine(loc, pairs.loc[m, "gene"], pairs.loc[m, "peak"])
        out[f"S_heldout_seed{s}"] = h
        hs.append(f"S_heldout_seed{s}")
        ins.append(f"S_insample_seed{s}")
    out["S_heldout"] = out[hs].mean(axis=1)
    out["S_insample"] = out[ins].mean(axis=1)
    out["distance"] = -out["dist"].astype(float)
    if not args.no_metacell:
        out["metacell_corr"], k = metacell_corr(pairs, args.runs_root / f"{args.prefix}_full_seed{args.seeds[0]}",
                                                common.inputs()["pbmc"])
        n_nan = int(out["metacell_corr"].isna().sum())
        out["metacell_corr"] = out["metacell_corr"].fillna(0.0)  # undefined (zero-variance feature) = no evidence
        print(f"metacells: {k}; metacell_corr undefined for {n_nan} pairs (set to 0)")
    out["random"] = np.random.default_rng(0).random(len(out))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    sc = [c for c in out.columns if c.startswith("S_")] + ["distance", "random"] + \
        (["metacell_corr"] if "metacell_corr" in out else [])
    print(out[sc].corr(method="spearman").round(3).to_string())


if __name__ == "__main__":
    main()
