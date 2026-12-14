r"""
Write ``thesis_exp/redundancy/config_check.json``: proof that the canonical GLUE
configuration was used (inputs, graph structure, resolved arguments from the
real run, preprocessing) and the list of task-required deviations.

Usage: python -m thesis_exp.redundancy.config_check --config configs/train_canon_seed0.json
"""

import argparse
import json
from pathlib import Path

import networkx as nx
import numpy as np

from . import core
from .canonical import CANONICAL

DEVIATIONS = [
    "Analysis-only interventions on the trained canonical checkpoint (no retraining): "
    "message_passing=False with R'=A_0 R (step 5a); per-edge gates g' with R'=A_g'^-1 A_0 R (step 5b); "
    "all-ones gate tensor attached for gradients (step 7); orthogonal rotation of latent means (step 8).",
    "Step 6 (optional) continues training the canonical checkpoint for 2 epochs with fresh default "
    "optimizers for (A_0, R) and (I, A_0 R), on all training cells without val_split, no early stopping.",
    "Unpaired training on the 26,107 training cells of both modalities with distinct obs_names "
    "(rna_*/atac_* model IDs from the Experiment J split file); no use_obs_names, no labels.",
    "run_GLUE.py passes edge_weight='weight', edge_sign='sign' to fit(); scglue 0.4.1 (master) fit() has no "
    "such kwargs and reads exactly these edge attributes itself, so the call omits them (equivalent).",
    "Library pins for scglue 0.4.1 compatibility (pandas<3, anndata 0.11.4, scanpy 1.11.5, zarr<3); "
    "no scglue source change besides the default-off GraphEncoder flags.",
]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    a = p.parse_args()
    cfg = core.load_config(a.config)
    run = Path(cfg["out_root"]) / cfg["run_name"]
    d = cfg["data"]
    graph = nx.read_graphml(d["graph"])
    w = np.array([e["weight"] for _, _, e in graph.edges(data=True)], dtype=float)
    sg = np.array([e["sign"] for _, _, e in graph.edges(data=True)], dtype=float)
    n_self = nx.number_of_selfloops(graph)
    pairs = {frozenset((u, v)) for u, v in graph.edges() if u != v}
    measured = dict(vertices=graph.number_of_nodes(), unique_pairs=len(pairs),
                    directed_nonself_edges=graph.number_of_edges() - n_self, self_loops=n_self,
                    weight=dict(min=float(w.min()), median=float(np.median(w)), max=float(w.max())),
                    sign=dict(unique=sorted(set(sg.tolist()))))
    expected = cfg["expected"]
    graph_ok = (measured["vertices"] == expected["vertices"] and measured["unique_pairs"] == expected["unique_pairs"]
                and measured["directed_nonself_edges"] == expected["directed_nonself"]
                and measured["self_loops"] == expected["self_loops"]
                and measured["weight"]["min"] == measured["weight"]["max"] == 1.0
                and measured["sign"]["unique"] == [1.0])
    resolved = json.loads((run / "resolved_args.json").read_text())
    receipt = json.loads((run / "receipt.json").read_text())
    prepared = json.loads((Path(d["canonical_dir"]) / "PREPARED.json").read_text())
    args_ok = (resolved["init"]["latent_dim"] == 50 and resolved["init"]["h_depth"] == 2
               and resolved["init"]["h_dim"] == 256 and resolved["init"]["dropout"] == 0.2
               and resolved["compile"]["lam_graph"] == 0.02 and resolved["compile"]["lam_align"] == 0.05
               and resolved["compile"]["lr"] == 2e-3 and resolved["pretrain_fit"]["neg_samples"] == 10
               and resolved["pretrain_fit"]["val_split"] == 0.1 and resolved["pretrain_fit"]["data_batch_size"] == 128
               and resolved["stages_run"] == ["pretrain", "balancing", "fine-tune"]
               and "max_epochs" not in resolved["pretrain_fit"] and "max_epochs" not in resolved["finetune_fit"])
    check = dict(
        files_sha256={
            "graph": dict(path=d["graph"], sha256=core.sha256_file(d["graph"])),
            "rna_source": dict(path=d["rna_prepared"], sha256=core.sha256_file(d["rna_prepared"])),
            "atac_source": dict(path=d["atac_prepared"], sha256=core.sha256_file(d["atac_prepared"])),
            "rna_model_input": dict(path=d["rna"], sha256=core.sha256_file(d["rna"])),
            "atac_model_input": dict(path=d["atac"], sha256=core.sha256_file(d["atac"])),
            "split": dict(path=cfg["split_file"], source=cfg["split_source"],
                          sha256=core.sha256_file(core.REPO / cfg["split_file"]),
                          counts=cfg["split_counts"], split_seed=8036221),
        },
        graph_measured=measured, graph_matches_canonical=graph_ok,
        preprocessing=dict(CANONICAL["preprocess"], measured=prepared),
        resolved_training_args=resolved,
        training_log=receipt.get("training_log"),
        run=dict(path=str(run), git=receipt["git"], config_sha256=receipt["config_sha256"]),
        intentional_deviations=DEVIATIONS,
        noncanonical_runs_kept_as_sensitivity=[
            "checkpoint_gcn_seed0 and its certify/stationarity/rotation/dynamics runs: Experiment J inputs "
            "(RNA library size computed on HVGs only; custom LSI/PCA) and fit_SCGLUE (fine-tune seed+1)."],
    )
    check["compliant"] = bool(graph_ok and args_ok and prepared["rna"]["n_highly_variable"] == 2000
                              and prepared["atac"]["n_highly_variable"] == 45464)
    out = core.HERE / "config_check.json"
    out.write_text(json.dumps(check, indent=2, default=str))
    print(json.dumps({k: check[k] for k in ("graph_measured", "graph_matches_canonical", "compliant")}, indent=2))


if __name__ == "__main__":
    main()
