"""Pairing arms for the pair-precision sweep.

Every arm returns a DataFrame of one-to-one pairs (columns `rna`, `atac`: original cell IDs).
Unlisted training cells stay unpaired. Truth (true partners, labels) is used only by
P-exact / coarsened-oracle / P-type by design, and by `diagnostics` (evaluation only).
"""
import zlib

import numpy as np
import pandas as pd

ARMS_S1 = ["U", "P-exact", "P-k10", "P-k50", "P-k200", "P-type",
           "P-leiden-0.5", "P-leiden-1", "P-leiden-2", "P-random"]
ARMS_S2 = ["U", "P-leiden-0.5", "P-leiden-1", "P-leiden-2", "P-random"]
NEEDS_U = {a for a in ARMS_S1 if a != "U"}  # diagnostics (and Leiden pairing) use the U run of the same seed


def arm_rng(arm: str, seed: int) -> np.random.Generator:
    return np.random.default_rng([seed, zlib.crc32(arm.encode())])


def derangement(n: int, rng: np.random.Generator) -> np.ndarray:
    """Uniform random derangement by rejection (n>=2); identity for n<2 (no derangement exists)."""
    if n < 2:
        return np.arange(n)
    ar = np.arange(n)
    while True:  # acceptance probability -> 1/e, so this terminates quickly
        p = rng.permutation(n)
        if not (p == ar).any():
            return p


def group_derangement(groups: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """perm[i] = partner index of i; partners drawn within the same group, never i itself if possible."""
    perm = np.arange(groups.size)
    for g in pd.unique(groups):
        idx = np.flatnonzero(groups == g)
        perm[idx] = idx[derangement(idx.size, rng)]
    return perm


def kmeans_groups(x_pca: np.ndarray, k: int, seed: int) -> np.ndarray:
    from sklearn.cluster import KMeans
    n_clusters = max(1, int(round(x_pca.shape[0] / k)))
    km = KMeans(n_clusters=n_clusters, n_init=1, random_state=seed)
    return km.fit_predict(x_pca[:, :50])


def leiden_clusters(z_rna: np.ndarray, z_atac: np.ndarray, resolution: float, seed: int) -> np.ndarray:
    """Leiden on the joint U embedding of training cells of both modalities (labels for rows of vstack)."""
    import anndata as ad
    import scanpy as sc
    joint = ad.AnnData(np.zeros((z_rna.shape[0] + z_atac.shape[0], 1), dtype=np.float32))
    joint.obsm["X_u"] = np.vstack([z_rna, z_atac]).astype(np.float32)
    sc.pp.neighbors(joint, use_rep="X_u", n_neighbors=15, random_state=seed)
    sc.tl.leiden(joint, resolution=resolution, random_state=seed, flavor="igraph",
                 n_iterations=2, directed=False, key_added="leiden")
    return joint.obs["leiden"].astype(str).to_numpy()


def cluster_pairs(rna_ids, atac_ids, rna_lab, atac_lab, rng) -> pd.DataFrame:
    """Within each cluster pair min(n_RNA, n_ATAC) randomly chosen RNA and ATAC cells."""
    out = []
    for g in np.union1d(rna_lab, atac_lab):
        r = rna_ids[rna_lab == g]
        a = atac_ids[atac_lab == g]
        m = min(r.size, a.size)
        if m:
            out.append(pd.DataFrame(dict(rna=rng.choice(r, m, replace=False),
                                         atac=rng.choice(a, m, replace=False))))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(dict(rna=[], atac=[]))


def make_pairs(arm: str, setting: str, seed: int, rna_ids: np.ndarray, atac_ids: np.ndarray,
               rna_pca: np.ndarray = None, cell_type: np.ndarray = None,
               u_z_rna: np.ndarray = None, u_z_atac: np.ndarray = None) -> pd.DataFrame:
    """rna_pca / cell_type are row-aligned with rna_ids; u_z_* row-aligned with rna_ids / atac_ids."""
    rng = arm_rng(arm, seed)
    if arm == "U":
        return pd.DataFrame(dict(rna=[], atac=[]), dtype=str)
    if arm.startswith("P-leiden-"):
        res = float(arm.rsplit("-", 1)[1])
        lab = leiden_clusters(u_z_rna, u_z_atac, res, seed)
        return cluster_pairs(rna_ids, atac_ids, lab[:rna_ids.size], lab[rna_ids.size:], rng)
    if setting == "S2":
        if arm == "P-random":
            m = min(rna_ids.size, atac_ids.size)
            return pd.DataFrame(dict(rna=rng.choice(rna_ids, m, replace=False),
                                     atac=rng.choice(atac_ids, m, replace=False)))
        raise ValueError(f"Arm {arm} not defined for S2")
    # S1: identical cell sets in both modalities
    if not np.array_equal(rna_ids, atac_ids):
        raise RuntimeError("S1 requires shared cells")
    n = rna_ids.size
    if arm == "P-exact":
        perm = np.arange(n)
    elif arm.startswith("P-k"):
        perm = group_derangement(kmeans_groups(rna_pca, int(arm[3:]), seed), rng)
    elif arm == "P-type":
        perm = group_derangement(np.asarray(cell_type), rng)
    elif arm == "P-random":
        perm = derangement(n, rng)
    else:
        raise ValueError(arm)
    return pd.DataFrame(dict(rna=rna_ids, atac=atac_ids[perm]))


def diagnostics(pairs: pd.DataFrame, n_rna: int, n_atac: int, type_of: pd.Series,
                u_z_rna: pd.DataFrame = None, u_z_atac: pd.DataFrame = None) -> dict:
    """Evaluation-only diagnostics. type_of: cell_id -> cell type. u_z_*: U embeddings indexed by cell_id
    (u_z_atac must cover the true partners of paired RNA cells)."""
    n = len(pairs)
    d = dict(n_pairs=n, n_rna_train=n_rna, n_atac_train=n_atac,
             coverage=2 * n / (n_rna + n_atac),
             frac_exact=float((pairs.rna == pairs.atac).mean()) if n else float("nan"),
             frac_same_type=float((type_of.loc[pairs.rna].to_numpy() ==
                                   type_of.loc[pairs.atac].to_numpy()).mean()) if n else float("nan"))
    if n and u_z_rna is not None:
        za = u_z_atac.loc[pairs.atac].to_numpy()
        zt = u_z_atac.loc[pairs.rna].to_numpy()  # true ATAC partner of each paired RNA cell
        zr = u_z_rna.loc[pairs.rna].to_numpy()
        rng = np.random.default_rng(0)
        zrand = u_z_atac.to_numpy()[rng.integers(0, len(u_z_atac), n)]
        d.update(mean_dist_partner_to_true=float(np.linalg.norm(za - zt, axis=1).mean()),
                 mean_dist_rna_to_partner=float(np.linalg.norm(zr - za, axis=1).mean()),
                 mean_dist_true_to_random_ref=float(np.linalg.norm(zrand - zt, axis=1).mean()))
    return d


def apply_names(rna, atac, pairs: pd.DataFrame):
    """Paired cells share obs_names 'pairNNNNNN'; unpaired keep '<cell_id>_RNA' / '<cell_id>_ATAC'."""
    names = {f"pair{j:06d}": None for j in range(len(pairs))}
    rmap = dict(zip(pairs.rna, names))
    amap = dict(zip(pairs.atac, names))
    rna.obs_names = [rmap.get(c, c + "_RNA") for c in rna.obs.cell_id]
    atac.obs_names = [amap.get(c, c + "_ATAC") for c in atac.obs.cell_id]
    if not (rna.obs_names.is_unique and atac.obs_names.is_unique):
        raise RuntimeError("Pairing is not one-to-one")
    return rna, atac
