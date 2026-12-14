r"""
Evaluation for ablation2x2 (validation cells only; true pairing and labels are
used here and nowhere else).

``integration_metrics`` mirrors ``evaluation/workflow/scripts/cell_integration.py``:
cells of both modalities are pooled, ``domain`` = modality, the unimodal
reference for neighbor conservation is X_pca (RNA) / X_lsi (ATAC), and FOSCTTM
is averaged over both directions of the true pairing.

``graph_probe_metrics`` scores the graph decoder on a fixed probe set of
positive (original-graph) and negative gene-peak pairs, using the posterior
mean of the feature embeddings.
"""
import numpy as np
import pandas as pd
import scglue
import scglue.metrics  # not imported by scglue/__init__
from sklearn.metrics import roc_auc_score

METRIC_NAMES = [
    "mean_average_precision",
    "normalized_mutual_info",
    "avg_silhouette_width",
    "avg_silhouette_width_batch",
    "graph_connectivity",
    "foscttm",
    "neighbor_conservation",
    "seurat_alignment_score",
]


def integration_metrics(rna_latent, atac_latent, rna_uni, atac_uni, cell_type):
    r"""
    Parameters
    ----------
    rna_latent, atac_latent
        Embeddings of the same validation cells, rows in identical (paired) order
    rna_uni, atac_uni
        Unimodal representations (same dimensionality), same row order
    cell_type
        Labels for those cells
    """
    rna_latent, atac_latent = np.asarray(rna_latent), np.asarray(atac_latent)
    if rna_latent.shape != atac_latent.shape:
        raise ValueError("Paired latents must have identical shapes")
    n = rna_latent.shape[0]
    ct = np.asarray(cell_type)
    latent = np.concatenate([rna_latent, atac_latent])
    uni = np.concatenate([np.asarray(rna_uni), np.asarray(atac_uni)])
    cts = np.concatenate([ct, ct])
    domain = np.array(["rna"] * n + ["atac"] * n)
    m = scglue.metrics
    out = {
        "mean_average_precision": m.mean_average_precision(latent, cts),
        "normalized_mutual_info": m.normalized_mutual_info(latent, cts),
        "avg_silhouette_width": m.avg_silhouette_width(latent, cts),
        "graph_connectivity": m.graph_connectivity(latent, cts),
        "seurat_alignment_score": m.seurat_alignment_score(latent, domain, random_state=0),
        "avg_silhouette_width_batch": m.avg_silhouette_width_batch(latent, domain, cts),
        "neighbor_conservation": m.neighbor_conservation(latent, uni, domain),
        "foscttm": float(np.concatenate(m.foscttm(rna_latent, atac_latent)).mean()),
    }
    return {k: float(out[k]) for k in METRIC_NAMES}


def _bce(logits, y):
    # -log Bernoulli(y | sigmoid(logits)), numerically stable
    return np.logaddexp(0, logits) - y * logits


def graph_probe_metrics(feature_embedding: pd.DataFrame, probe: pd.DataFrame):
    r"""
    Parameters
    ----------
    feature_embedding
        Posterior-mean feature embeddings indexed by vertex name
    probe
        Columns gene, peak, label (1/0), sign, in_rewired_graph
    """
    v = feature_embedding
    logits = probe["sign"].to_numpy() * np.einsum(
        "ij,ij->i", v.loc[probe.gene].to_numpy(), v.loc[probe.peak].to_numpy()
    )
    y = probe["label"].to_numpy().astype(float)
    nll = _bce(logits, y)
    pos, neg = y == 1, y == 0
    out = {
        "probe_nll_pos": float(nll[pos].mean()),
        "probe_nll_neg": float(nll[neg].mean()),
        "probe_nll_balanced": float((nll[pos].mean() + nll[neg].mean()) / 2),
        "probe_auroc": float(roc_auc_score(y, logits)),
    }
    if "in_rewired_graph" in probe:
        notrw = pos & (probe["in_rewired_graph"].to_numpy() == 0)
        if notrw.any():
            out["probe_nll_pos_not_in_rewired"] = float(nll[notrw].mean())
    return out
