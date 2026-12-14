r"""
Validation-cell integration metrics (the 8 thesis metrics).

True pairing and cell-type labels are used only here. Test cells are never
loaded (``partition`` is fixed to ``validation``).

Usage: python -m thesis_exp.redundancy.evaluate --config CFG --model final.dill --out DIR
"""

import argparse
import json
from pathlib import Path

import numpy as np

import scglue
import scglue.metrics

from . import core

PARTITION = "validation"  # hard-coded: test cells are never evaluated


def evaluate(model, cfg) -> dict:
    split = core.load_split(cfg)
    rows = split[split["partition"] == PARTITION]
    adatas = core.load_adatas(cfg, partition=PARTITION)
    core.configure(adatas)
    for k in core.KEYS:  # rows of both modalities follow split order -> paired
        assert np.array_equal(adatas[k].obs_names, rows[f"{k}_model_id"])
    ct_rna = rows["rna_cell_type"].to_numpy()
    if not np.array_equal(ct_rna, rows["atac_cell_type"].to_numpy()):
        raise RuntimeError("RNA and ATAC cell types differ for paired cells")
    z = {k: model.encode_data(k, adatas[k]) for k in core.KEYS}
    uni = {k: adatas[k].obsm[core.REPS[k]] for k in core.KEYS}
    n = len(rows)
    x = np.concatenate([z["rna"], z["atac"]])
    ct = np.concatenate([ct_rna, ct_rna])
    dom = np.array(["RNA"] * n + ["ATAC"] * n)
    u = np.concatenate([uni["rna"], uni["atac"]])
    fos = np.concatenate(scglue.metrics.foscttm(z["rna"], z["atac"]))
    return dict(
        n_cells_per_modality=n,
        MAP=scglue.metrics.mean_average_precision(x, ct),
        NMI=scglue.metrics.normalized_mutual_info(x, ct),
        cell_type_ASW=scglue.metrics.avg_silhouette_width(x, ct),
        omics_ASW=scglue.metrics.avg_silhouette_width_batch(x, dom, ct),
        graph_connectivity=scglue.metrics.graph_connectivity(x, ct),
        FOSCTTM=float(fos.mean()),
        neighbor_conservation=scglue.metrics.neighbor_conservation(x, u, dom),
        SAS=scglue.metrics.seurat_alignment_score(x, dom, random_state=0),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    cfg = core.load_config(a.config)
    model = scglue.models.load_model(a.model)
    metrics = evaluate(model, cfg)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "validation_metrics.json").write_text(json.dumps(metrics, indent=2, default=float))
    print(json.dumps(metrics, indent=2, default=float))


if __name__ == "__main__":
    main()
