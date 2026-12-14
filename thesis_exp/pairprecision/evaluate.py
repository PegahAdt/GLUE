"""Eight integration metrics on validation cells (mirrors evaluation/workflow/scripts/cell_integration.py
on origin/integration/thesis-release-candidate). True pairing and labels are used only here.
Test cells are never passed to this module."""
import numpy as np
import scglue
import scglue.metrics

METRICS = ["mean_average_precision", "normalized_mutual_info", "avg_silhouette_width",
           "avg_silhouette_width_batch", "graph_connectivity", "foscttm",
           "neighbor_conservation", "seurat_alignment_score"]


def evaluate(z_rna, z_atac, ct_rna, ct_atac, uni_rna, uni_atac) -> dict:
    """Row i of the RNA arrays and row i of the ATAC arrays must be the same validation cell."""
    if z_rna.shape[0] != z_atac.shape[0]:
        raise ValueError("Validation embeddings must be row-paired")
    x = np.concatenate([z_rna, z_atac])
    ct = np.concatenate([ct_rna, ct_atac])
    dom = np.array(["RNA"] * len(z_rna) + ["ATAC"] * len(z_atac))
    uni = np.concatenate([uni_rna, uni_atac])
    fx, fy = scglue.metrics.foscttm(z_rna, z_atac)
    return {
        "mean_average_precision": scglue.metrics.mean_average_precision(x, ct),
        "normalized_mutual_info": scglue.metrics.normalized_mutual_info(x, ct),
        "avg_silhouette_width": scglue.metrics.avg_silhouette_width(x, ct),
        "graph_connectivity": scglue.metrics.graph_connectivity(x, ct),
        "seurat_alignment_score": scglue.metrics.seurat_alignment_score(x, dom, random_state=0),
        "avg_silhouette_width_batch": scglue.metrics.avg_silhouette_width_batch(x, dom, ct),
        "neighbor_conservation": scglue.metrics.neighbor_conservation(x, uni, dom),
        "foscttm": float(np.concatenate([fx, fy]).mean()),
    }
