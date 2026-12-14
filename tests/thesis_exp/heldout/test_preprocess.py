import pathlib
import sys

import anndata as ad
import numpy as np
import scanpy as sc
import scipy.sparse as sp

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "thesis_exp" / "heldout"))
import preprocess  # noqa: E402

import scglue  # noqa: E402


def _toy(seed=0, n=300, m=400):
    rng = np.random.default_rng(seed)
    X = sp.csr_matrix(rng.poisson(0.3, size=(n, m)).astype(np.float32))
    return X


def test_lsi_matches_scglue_when_fit_on_all_cells():
    X = _toy()
    a = ad.AnnData(X)
    scglue.data.lsi(a, n_components=20, use_highly_variable=False, n_iter=15)
    ours = preprocess.AtacLSI(n_components=20, n_iter=15).fit_transform(X)
    np.testing.assert_allclose(ours, a.obsm["X_lsi"], rtol=1e-3, atol=1e-3)


def test_lsi_projection_of_training_cells_is_consistent():
    X = _toy(1)
    lsi = preprocess.AtacLSI(n_components=20, n_iter=15)
    fit = lsi.fit_transform(X)
    np.testing.assert_allclose(lsi.transform(X), fit, rtol=1e-3, atol=1e-3)


def test_pca_matches_scanpy_when_fit_on_all_cells():
    X = _toy(2, m=200)
    hvg = np.zeros(200, dtype=bool)
    hvg[:120] = True
    a = ad.AnnData(X.copy())
    sc.pp.normalize_total(a)
    a = a[:, hvg].copy()
    sc.pp.log1p(a)
    sc.pp.scale(a, max_value=10)
    sc.tl.pca(a, n_comps=15, svd_solver="arpack")
    p = preprocess.RnaPCA(n_comps=15)
    ours = p.fit_transform(X[:, hvg], X)
    ref = a.obsm["X_pca"]
    # PCs are defined up to sign
    sign = np.sign((ours * ref).sum(axis=0))
    np.testing.assert_allclose(ours * sign, ref, rtol=1e-3, atol=1e-3)
    np.testing.assert_allclose(p.transform(X[:, hvg], X), ours, rtol=1e-4, atol=1e-4)
