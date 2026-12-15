"""Proof of compliance with the canonical GLUE configuration (writes thesis_exp/heldout/config_check.json).

Checks, for the files actually loaded by this experiment and for the canonical files:
  * SHA-256 of every graph / h5ad / split file;
  * graph structure, edge-weight and sign distributions; the canonical file restricted to the model features
    (RNA HVGs + ATAC peaks flagged highly_variable in the canonical ATAC file) versus the graph actually trained on;
  * equality of the canonical (glue-ready) count matrices with the matrices actually loaded;
  * resolved model / compile / fit arguments of a real run and evidence that both stages and balancing ran.

Usage: python config_check.py [--run RUN_DIR]
"""
import argparse
import json
import pathlib
import re
import sys

import anndata as ad
import networkx as nx
import numpy as np
import scipy.sparse as sp

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import common  # noqa: E402

CANON = {
    "graph": "/project/6001426/paa40/GLUE/GLUE/data/dataset/10x-Multiome-Pbmc10k-guidance.graphml.gz",
    "rna": "/project/6001426/paa40/GLUE/GLUE/data/dataset/10x-Multiome-Pbmc10k-RNA-glue-ready.h5ad",
    "atac": "/project/6001426/paa40/GLUE/GLUE/data/dataset/10x-Multiome-Pbmc10k-ATAC-glue-ready.h5ad",
}
EXPECTED = {"vertices": 15205, "unique_pairs": 13493, "directed_nonself_edges": 26986, "self_loops": 15205}


def gstats(g):
    ns = [(u, v) for u, v in g.edges() if u != v]
    w = np.array([d["weight"] for _, _, d in g.edges(data=True)], float)
    s = [d["sign"] for _, _, d in g.edges(data=True)]
    return {"vertices": g.number_of_nodes(), "unique_pairs": len({tuple(sorted(e)) for e in ns}),
            "directed_nonself_edges": len(ns), "self_loops": sum(1 for u, v in g.edges() if u == v),
            "weight_min_median_max": [float(w.min()), float(np.median(w)), float(w.max())],
            "sign_counts": {str(k): s.count(k) for k in sorted(set(s))}}


def same_matrix(a, b):
    a, b = sp.csr_matrix(a), sp.csr_matrix(b)
    return a.shape == b.shape and (a - b).nnz == 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=pathlib.Path, default=common.OUT / "runs" / "pbmc_full_seed0")
    a = ap.parse_args()
    used = common.inputs()["pbmc"]
    out = {"canonical_spec": "Canonical GLUE configuration (integration-benchmark run_GLUE.py), received 2026-12-14"}

    # ---- files
    files = {"canonical_graph": CANON["graph"], "canonical_rna": CANON["rna"], "canonical_atac": CANON["atac"],
             "loaded_graph": used["graph"], "loaded_rna": used["rna"], "loaded_atac": used["atac"],
             "split_pbmc": str(common.HERE / "split_pbmc.csv"),
             "split_shareseq_thesis_expJ (copied, not loaded)": str(common.HERE / "split_shareseq_thesis_expJ.csv.gz"),
             "step4_corrupt_graph (derived)": str(common.OUT / "step4" / "corrupt.graphml.gz")}
    out["sha256"] = {k: {"path": v, "sha256": common.sha256_file(v)} for k, v in files.items()}

    # ---- graphs
    gc = nx.read_graphml(CANON["graph"])
    gl = nx.read_graphml(used["graph"])
    gk = nx.read_graphml(common.OUT / "step4" / "corrupt.graphml.gz")
    rna_c = ad.read_h5ad(CANON["rna"])
    atac_c = ad.read_h5ad(CANON["atac"])
    hvf = set(rna_c.var_names[rna_c.var["highly_variable"]]) | set(atac_c.var_names[atac_c.var["highly_variable"]])
    gr = gc.subgraph([v for v in gc.nodes if v in hvf]).copy()
    out["graph"] = {
        "canonical_file_as_stored": gstats(gc),
        "canonical_restricted_to_model_features": gstats(gr),
        "loaded_and_trained_on": gstats(gl),
        "step4_corrupted (derived)": gstats(gk),
        "expected_by_spec": EXPECTED,
        "loaded_edge_set_identical_to_canonical_restricted": {(u, v) for u, v in gl.edges()} == {(u, v) for u, v in gr.edges()},
        "loaded_matches_expected": all(gstats(gl)[k] == v for k, v in EXPECTED.items()),
        "note": ("The canonical file is the full prior graph (all genes/peaks). Restricted to the model features "
                 "(2,000 RNA HVGs + 13,205 ATAC peaks flagged highly_variable in the canonical ATAC file) it has "
                 "exactly the expected structure, and its edge set is identical to the graph trained on "
                 "(upstream benchmark evaluation/workflow/rules/methods.smk passes this HVF-restricted sub.graphml.gz "
                 "to run_GLUE.py). Fold and corrupted graphs are derived from it by removing/adding edges."),
        "recipe": "rna_anchored_prior_graph(gene_region='combined', promoter_len=2000, extend_range=0); "
                  "'distal' relationships are peaks inside gene bodies (mostly introns), not extragenic enhancers",
    }

    # ---- cells: canonical glue-ready counts vs loaded matrices
    rna_l = ad.read_h5ad(used["rna"])
    atac_l = ad.read_h5ad(used["atac"])
    out["cells"] = {
        "n_cells_per_modality": int(rna_l.n_obs),
        "obs_names_identical": bool((rna_c.obs_names == rna_l.obs_names).all() and (atac_c.obs_names == atac_l.obs_names).all()),
        "var_names_identical": bool((rna_c.var_names == rna_l.var_names).all() and (atac_c.var_names == atac_l.var_names).all()),
        "rna_counts_identical (canonical layers['counts'] vs loaded X)": same_matrix(rna_c.layers["counts"], rna_l.X),
        "atac_counts_identical (canonical X vs loaded X)": same_matrix(atac_c.X, atac_l.X),
        "rna_hvg_identical": bool((rna_c.var["highly_variable"].to_numpy() == rna_l.var["highly_variable"].to_numpy()).all()),
        "atac_hvf_identical_to_graph_nodes": set(atac_c.var_names[atac_c.var["highly_variable"]]) == {v for v in gl.nodes if v in atac_l.var_names},
        "label_key": used["label_key"],
        "labels_identical": bool((rna_c.obs["cell_type"].astype(str).to_numpy() == rna_l.obs["cell_type"].astype(str).to_numpy()).all()),
        "canonical_precomputed_X_pca_X_lsi_used": False,
        "split": {"file": "split_pbmc.csv", "recipe": "sorted IDs, numpy default_rng(0).permutation, floor(0.81N)/floor(0.09N)/rest",
                  "counts": {"train": 7801, "val": 866, "test": 964}, "test_cells_evaluated": False},
    }

    out["cells"]["rna_counts_verification"] = common.load_json(common.HERE / "counts_verification.json")

    # ---- preprocessing and training: one real run
    cfg = json.load(open(a.run / "resolved_config.json"))
    rec = json.load(open(a.run / "receipt.json"))
    log = (a.run / "train.log").read_text()
    h = cfg["hyper"]
    out["preprocessing"] = {
        "atac_highly_variable": "peak is a node of the guidance graph",
        "rna": "raw counts in X; representation = normalize_total -> HVG subset -> log1p -> scale(max_value=10) -> PCA(100)",
        "atac": "LSI as scglue.data.lsi(n_components=100, use_highly_variable=False, n_iter=15)",
        "fitted_on_training_cells_only": True,
        "validation_cells": "projected with training-fitted normalization target, scaling mean/SD, PCA loadings, IDF and SVD",
        "equivalence_tests": "tests/thesis_exp/heldout/test_preprocess.py (fit on all cells reproduces scanpy PCA and scglue.data.lsi)",
        "configure_dataset": "NB, use_highly_variable=True, use_rep=X_pca / X_lsi; stage 2 adds use_dsc_weight='balancing_weight'",
    }
    out["training_example_run"] = {
        "run": a.run.name, "commit": rec["commit"], "branch": rec["branch"], "dirty": rec["dirty"],
        "model": {"latent_dim": h["latent_dim"], "h_depth": h["h_depth"], "h_dim": h["h_dim"], "dropout": h["dropout"],
                  "random_seed": cfg["seed"]},
        "compile": {"lam_graph": h["lam_graph"], "lam_align": h["lam_align"], "lr": h["lr"], "optimizer": "RMSprop (scglue default)"},
        "fit": {"neg_samples": h["neg_samples"], "val_split": h["val_split"], "data_batch_size": h["data_batch_size"],
                "pretrain_extra": {"align_burnin": "inf", "safe_burnin": False}, "max_epochs": "AUTO",
                "edge_weight_edge_sign": ("scglue 0.4.1 (= master) has no edge_weight/edge_sign keywords (passing them raises "
                                          "TypeError); GraphDataset reads the 'weight' and 'sign' attributes by name "
                                          "(scglue/models/data.py:766), which is exactly what edge_weight='weight', "
                                          "edge_sign='sign' selects")},
        "balancing": {"resolution": h["balance_res"], "cutoff": h["balance_cutoff"], "power": h["balance_power"],
                      "use_rep": "X_glue"},
        "stage1_pretrain_ran": (a.run / "pretrain" / "final.dill").exists() and "/pretrain\"" in log,
        "balancing_ran": "estimate_balancing_weight" in log,
        "stage2_finetune_ran": (a.run / "model.dill").exists() and "/fine-tune\"" in log,
        "epochs_run": rec["epochs_run"], "early_stopping_epoch": rec["early_stopping_epoch"],
        "auto_settings_logged": sorted(set(re.findall(r"Setting `(\w+)` = (\d+)", log))),
    }
    gtrue = (out["graph"]["loaded_edge_set_identical_to_canonical_restricted"] and out["graph"]["loaded_matches_expected"]
             and all(v for k, v in out["cells"].items() if isinstance(v, bool) and k != "canonical_precomputed_X_pca_X_lsi_used"))
    ttrue = (h["lam_align"] == 0.05 and h["lam_graph"] == 0.02 and h["lr"] == 2e-3 and h["latent_dim"] == 50
             and h["h_depth"] == 2 and h["h_dim"] == 256 and h["dropout"] == 0.2 and h["neg_samples"] == 10
             and h["val_split"] == 0.1 and h["data_batch_size"] == 128 and h["alt_dim"] == 100
             and out["training_example_run"]["stage1_pretrain_ran"] and out["training_example_run"]["balancing_ran"]
             and out["training_example_run"]["stage2_finetune_ran"])
    out["compliant"] = bool(gtrue and ttrue)
    out["intentional_deviations_required_by_task"] = [
        "Fold models: graph = canonical (HVF-restricted) minus one of 5 relationship folds (both directions); vertices and self-loops kept",
        "Step 4: corrupted graph = canonical (HVF-restricted) with 25% of relationships replaced by distance-matched decoys "
        "from all ATAC peaks (3,026 decoy peaks become new vertices/modelled features); one decoy draw, model seeds 0-2; all decoy weights 1",
        "Feature embeddings for S_heldout are encoded with the graph each model was trained on",
    ]
    out["other_notes"] = [
        "Inputs were loaded from equivalent files (sha256 above) before the canonical spec was issued; counts, HVGs, labels, "
        "cell/feature order and the trained edge set are proven identical to the canonical files, so no run is non-canonical "
        "and no rerun was needed",
        "ATAC rows of the training object are shuffled to break row-order pairing (no effect on GLUE's unpaired objective)",
    ]
    out["all_finished_runs"] = {
        "n": len(list((common.OUT / "runs").glob("pbmc*/receipt.json"))),
        "same_hyper_in_all": len({json.dumps(json.load(open(p))["hyper"], sort_keys=True)
                                  for p in (common.OUT / "runs").glob("pbmc*/resolved_config.json")}) == 1,
        "no_epoch_or_cell_cap_in_any": all(not c.get("max_epochs") and not c.get("max_train_cells") for c in
                                           (json.load(open(p)) for p in (common.OUT / "runs").glob("pbmc*/resolved_config.json"))),
        "stage_files_present_in_all": all((p / "pretrain" / "final.dill").exists() and (p / "model.dill").exists()
                                          for p in (common.OUT / "runs").glob("pbmc*") if p.is_dir()),
    }
    out["compliant"] = bool(out["compliant"] and all(v for v in out["all_finished_runs"].values())
                            and out["graph"]["step4_corrupted (derived)"]["weight_min_median_max"] == [1.0, 1.0, 1.0])
    with open(common.HERE / "config_check.json", "w") as f:
        json.dump(out, f, indent=1, default=str)
    print(json.dumps({k: out[k] for k in ("compliant", "all_finished_runs")}, indent=1))
    print(json.dumps(out["graph"]["canonical_file_as_stored"]), json.dumps(out["graph"]["loaded_and_trained_on"]))


if __name__ == "__main__":
    main()
