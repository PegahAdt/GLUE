"""Train-fitted, projectable versions of the preprocessing in upstream evaluation/workflow/scripts/run_GLUE.py.

Upstream computes PCA (RNA) and LSI (ATAC) on every cell. Here both are fitted on training cells only and
validation cells are projected with the training transform, so validation cells never influence training.
With fit cells == all cells, ``RnaPCA``/``AtacLSI`` reproduce upstream's representation (tested in
tests/thesis_exp/heldout/test_preprocess.py).
"""
import numpy as np
import scipy.sparse as sp
import sklearn.utils.extmath
from sklearn.decomposition import PCA
from sklearn.preprocessing import normalize


def _dense(x):
    return x.toarray() if sp.issparse(x) else np.asarray(x)


class RnaPCA:
    """normalize_total (target = median library size of fit cells) -> HVG -> log1p -> scale(max 10) -> PCA."""

    def __init__(self, n_comps=100, random_state=0):
        self.n_comps, self.random_state = n_comps, random_state

    def fit_transform(self, X_hvg_counts, X_all_counts):
        lib = np.asarray(X_all_counts.sum(axis=1)).ravel().astype(np.float64)
        self.target = float(np.median(lib[lib > 0]))
        # upstream normalizes on all genes then subsets HVGs: per-cell factor uses the full library size
        Xl = self._norm_with_lib(X_hvg_counts, lib)
        self.mean = Xl.mean(axis=0)
        self.std = Xl.std(axis=0, ddof=1)
        self.std[self.std == 0] = 1.0
        Xs = np.minimum((Xl - self.mean) / self.std, 10)
        self.pca = PCA(n_components=self.n_comps, svd_solver="arpack", random_state=self.random_state)
        return self.pca.fit_transform(Xs).astype(np.float32)

    def _norm_with_lib(self, X, lib):
        scale = np.divide(self.target, lib, out=np.zeros_like(lib), where=lib > 0)
        return np.log1p(_dense(X).astype(np.float64) * scale[:, None])

    def transform(self, X_hvg_counts, X_all_counts):
        lib = np.asarray(X_all_counts.sum(axis=1)).ravel().astype(np.float64)
        Xl = self._norm_with_lib(X_hvg_counts, lib)
        Xs = np.minimum((Xl - self.mean) / self.std, 10)
        return self.pca.transform(Xs).astype(np.float32)


class AtacLSI:
    """scglue.data.lsi (Seurat TF-IDF, l1, log1p(x*1e4), randomized SVD, per-cell standardization) with fold-in."""

    def __init__(self, n_components=100, n_iter=15, random_state=0):
        self.n_components, self.n_iter, self.random_state = n_components, n_iter, random_state

    def _norm(self, X):
        X = sp.csr_matrix(X, dtype=np.float64)
        rs = np.asarray(X.sum(axis=1)).ravel()
        tf = sp.diags(np.divide(1.0, rs, out=np.zeros_like(rs), where=rs > 0)) @ X
        Xt = tf @ sp.diags(self.idf)
        Xt = normalize(Xt, norm="l1")
        Xt.data = np.log1p(Xt.data * 1e4)
        return Xt

    def fit_transform(self, X):
        cs = np.asarray(X.sum(axis=0)).ravel().astype(np.float64)
        self.idf = np.divide(X.shape[0], cs, out=np.zeros_like(cs), where=cs > 0)
        Xn = self._norm(X)
        U, S, VT = sklearn.utils.extmath.randomized_svd(
            Xn, self.n_components, n_iter=self.n_iter, random_state=self.random_state)
        self.S, self.VT = S, VT
        return self._std(U)

    def transform(self, X):
        Xn = self._norm(X)
        U = (Xn @ self.VT.T) / self.S
        return self._std(np.asarray(U))

    @staticmethod
    def _std(U):
        U = U - U.mean(axis=1, keepdims=True)
        U = U / U.std(axis=1, ddof=1, keepdims=True)
        return U.astype(np.float32)
