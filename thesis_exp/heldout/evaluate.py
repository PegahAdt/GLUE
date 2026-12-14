"""Validation-cell integration metrics (8 scglue.metrics), following upstream evaluation/workflow/scripts/
cell_integration.py. True pairing and cell-type labels are used only here. Test cells are never touched.

neighbor_conservation uses each modality's train-fitted, projected PCA (RNA) / LSI (ATAC) representation as the
unimodal reference (upstream uses its precomputed unirep files).
"""
import json
import pathlib
import sys

import anndata as ad
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import common  # noqa: E402

import scglue  # noqa: E402
import scglue.metrics  # noqa: E402,F401

METRICS = ["mean_average_precision", "normalized_mutual_info", "avg_silhouette_width", "graph_connectivity",
           "seurat_alignment_score", "avg_silhouette_width_batch", "neighbor_conservation", "foscttm"]


def compute(rna_lat, atac_lat, rna_ct, atac_ct, rna_uni, atac_uni):
    lat = np.concatenate([rna_lat, atac_lat])
    ct = np.concatenate([rna_ct, atac_ct])
    dom = np.array(["scRNA-seq"] * len(rna_lat) + ["scATAC-seq"] * len(atac_lat))
    uni = np.concatenate([rna_uni, atac_uni])
    m = {
        "mean_average_precision": scglue.metrics.mean_average_precision(lat, ct),
        "normalized_mutual_info": scglue.metrics.normalized_mutual_info(lat, ct),
        "avg_silhouette_width": scglue.metrics.avg_silhouette_width(lat, ct),
        "graph_connectivity": scglue.metrics.graph_connectivity(lat, ct),
        "seurat_alignment_score": scglue.metrics.seurat_alignment_score(lat, dom, random_state=0),
        "avg_silhouette_width_batch": scglue.metrics.avg_silhouette_width_batch(lat, dom, ct),
        "neighbor_conservation": scglue.metrics.neighbor_conservation(lat, uni, dom),
        "foscttm": float(np.concatenate(scglue.metrics.foscttm(rna_lat, atac_lat)).mean()),
    }
    return {k: float(v) for k, v in m.items()}


def evaluate_run(run_dir, inputs=None):
    run_dir = pathlib.Path(run_dir)
    inputs = inputs or common.inputs()["pbmc"]
    e = np.load(run_dir / "val_embeddings.npz", allow_pickle=False)
    rna_ids = [x[: -len("_RNA")] for x in e["rna_ids"]]
    atac_ids = [x[: -len("_ATAC")] for x in e["atac_ids"]]
    assert rna_ids == atac_ids, "validation cells must be in matching order for FOSCTTM"
    split = __import__("pandas").read_csv(common.HERE / "split_pbmc.csv").set_index("cell_id")["partition"]
    assert (split.loc[rna_ids] == "val").all(), "only validation cells may be evaluated"
    key = inputs["label_key"]
    rna_ct = ad.read_h5ad(inputs["rna"], backed="r").obs.loc[rna_ids, key].astype(str).to_numpy()
    atac_ct = ad.read_h5ad(inputs["atac"], backed="r").obs.loc[atac_ids, key].astype(str).to_numpy()
    m = compute(e["rna"], e["atac"], rna_ct, atac_ct, e["rna_uni"], e["atac_uni"])
    with open(run_dir / "val_metrics.json", "w") as f:
        json.dump(m, f, indent=1)
    return m


if __name__ == "__main__":
    print(json.dumps(evaluate_run(sys.argv[1]), indent=1))
