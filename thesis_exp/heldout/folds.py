"""K-fold assignment of gene-peak relationships, stratified by gene and by TSS distance.

Within each gene, relationships are sorted by TSS distance and dealt round-robin into folds starting at a
seeded random offset, so (i) every gene with n relationships occupies min(n, K) folds and (ii) each gene's
near and far relationships are spread across folds. Offsets are drawn so that global fold sizes stay balanced.
"""
import numpy as np
import pandas as pd


def assign_folds(pairs: pd.DataFrame, k: int = 5, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    fold = np.full(len(pairs), -1, dtype=int)
    load = np.zeros(k, dtype=int)
    order = sorted(pairs.groupby("gene").indices.items(), key=lambda kv: kv[0])
    perm = rng.permutation(len(order))
    for j in perm:
        gene, idx = order[j]
        idx = idx[np.argsort(pairs["dist"].to_numpy()[idx], kind="stable")]
        n = len(idx)
        # choose offset that keeps global load balanced (ties broken randomly)
        cand = []
        for off in range(k):
            add = np.bincount((off + np.arange(n)) % k, minlength=k)
            cand.append((load + add).max())
        best = np.flatnonzero(np.asarray(cand) == min(cand))
        off = int(rng.choice(best))
        f = (off + np.arange(n)) % k
        fold[idx] = f
        load += np.bincount(f, minlength=k)
    assert (fold >= 0).all()
    return fold


def spread_report(pairs: pd.DataFrame) -> dict:
    g = pairs.groupby("gene").agg(n=("fold", "size"), nf=("fold", "nunique"))
    k = pairs["fold"].nunique()
    return {"genes": int(len(g)),
            "genes_with_max_spread": int((g["nf"] == np.minimum(g["n"], k)).sum())}
