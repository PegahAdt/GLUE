import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

from thesis_exp.pairprecision import pairing as P
from thesis_exp.pairprecision.run import check_partial_pairing


def test_derangement_has_no_fixed_points():
    rng = np.random.default_rng(0)
    for n in (2, 3, 10, 500):
        p = P.derangement(n, rng)
        assert sorted(p) == list(range(n))
        assert not (p == np.arange(n)).any()
    assert list(P.derangement(1, rng)) == [0]


def test_group_derangement_stays_within_group_and_one_to_one():
    rng = np.random.default_rng(1)
    groups = np.repeat(np.arange(20), 7)
    perm = P.group_derangement(groups, rng)
    assert sorted(perm) == list(range(groups.size))
    assert (groups[perm] == groups).all()
    assert not (perm == np.arange(groups.size)).any()


def test_s1_arms_one_to_one_and_exactness():
    rng = np.random.default_rng(0)
    ids = np.array([f"c{i:04d}" for i in range(400)])
    pca = rng.normal(size=(400, 50))
    ct = np.repeat(list("abcd"), 100)
    for arm, exact in (("P-exact", 1.0), ("P-k10", 0.0), ("P-type", 0.0), ("P-random", 0.0)):
        pairs = P.make_pairs(arm, "S1", 0, ids, ids, rna_pca=pca, cell_type=ct)
        assert pairs.rna.is_unique and pairs.atac.is_unique and len(pairs) == 400
        if arm == "P-k10":  # singleton k-means groups cannot be deranged; they stay exact (logged)
            assert (pairs.rna == pairs.atac).mean() < 0.05
        else:
            assert (pairs.rna == pairs.atac).mean() == exact
    pairs = P.make_pairs("P-type", "S1", 0, ids, ids, cell_type=ct)
    t = pd.Series(ct, index=ids)
    assert (t.loc[pairs.rna].to_numpy() == t.loc[pairs.atac].to_numpy()).all()


def test_cluster_pairs_min_per_cluster():
    rng = np.random.default_rng(0)
    r = np.array(["r1", "r2", "r3", "r4"]); rl = np.array(["x", "x", "x", "y"])
    a = np.array(["a1", "a2", "a3"]); al = np.array(["x", "y", "y"])
    pairs = P.cluster_pairs(r, a, rl, al, rng)
    assert len(pairs) == 2 and pairs.rna.is_unique and pairs.atac.is_unique


def _toy(n, genes, prefix):
    x = sp.csr_matrix(np.random.default_rng(0).poisson(1, size=(n, genes)).astype(np.float32))
    a = ad.AnnData(x, obs=pd.DataFrame(dict(cell_id=[f"c{i}" for i in range(n)]), index=[f"c{i}{prefix}" for i in range(n)]),
                   var=pd.DataFrame(index=[f"{prefix}g{j}" for j in range(genes)]))
    a.var["highly_variable"] = True
    a.obsm["X_rep"] = np.random.default_rng(1).normal(size=(n, 5)).astype(np.float32)
    return a


def test_upstream_partial_pairing_via_obs_names():
    import scglue
    rna, atac = _toy(30, 8, "_RNA"), _toy(30, 9, "_ATAC")
    pairs = pd.DataFrame(dict(rna=["c0", "c1", "c2", "c3"], atac=["c5", "c1", "c7", "c9"]))
    rna, atac = P.apply_names(rna, atac, pairs)
    for a in (rna, atac):
        scglue.models.configure_dataset(a, "NB", use_highly_variable=True, use_rep="X_rep", use_obs_names=True)
    res = check_partial_pairing(rna, atac, len(pairs))
    assert res["pass"], res
    assert res["view_size"] == 56
