"""Write thesis_exp/pairprecision/config_check.json (proof of canonical-configuration compliance).

Usage: python -m thesis_exp.pairprecision.config_check <run_id of one real canonical run, e.g. S1_U_s0>
"""
import json
import sys
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

from . import data as D
from .run import HYPER, RUNS

HERE = Path(__file__).resolve().parent
CANON = dict(latent_dim=50, h_depth=2, h_dim=256, dropout=0.2, lam_graph=0.02, lam_align=0.05, lr=2e-3,
             neg_samples=10, val_split=0.1, data_batch_size=128,
             balance_resolution=1.0, balance_cutoff=0.5, balance_power=4.0)


def main(run: str):
    prep = json.loads((D.cache_dir() / "canonical_prep.json").read_text())
    g = nx.read_graphml(D.GRAPH)
    w = np.array([d["weight"] for *_, d in g.edges(data=True)], dtype=float)
    s = pd.Series([d["sign"] for *_, d in g.edges(data=True)]).value_counts().to_dict()
    receipt = json.loads((D.out_root() / RUNS / run / "receipt.json").read_text())
    proc = receipt["procedure"]
    hyper_ok = all(HYPER[k] == v for k, v in CANON.items())
    proc_ok = (proc["stages_ran"] == ["pretrain", "balancing", "fine-tune"]
               and proc["compile_kws"]["lam_align"] == 0.05 and proc["compile_kws"]["lam_graph"] == 0.02
               and proc["init_kws"]["random_seed"] == receipt["seed"]
               and all(v == "balancing_weight" for v in proc["use_dsc_weight_finetune"].values()))
    graph_ok = (D.verify_graph(g) is not None and w.min() == w.max() == 1 and set(s) == {1})
    check = dict(
        files_sha256=prep["sources"] | {"split_in_branch": D.sha256_file(D.SPLIT),
                                        "rna_canonical_cache": prep["rna"]["sha256"],
                                        "atac_canonical_cache": prep["atac"]["sha256"]},
        graph=dict(**D.verify_graph(g), directed_edges_total=g.number_of_edges(),
                   weight=dict(min=float(w.min()), median=float(np.median(w)), max=float(w.max())),
                   sign_counts={str(k): int(v) for k, v in s.items()}, rebuilt=False),
        preprocessing=dict(
            fitted_on_training_cells_only=True, test_cells="present in the source h5ad files; dropped immediately after reading, never used for fitting, encoding or evaluation",
            rna=dict(steps="normalize_total(target=median training total, all genes) -> HVG subset (2000 = graph genes) "
                           "-> log1p -> scale(max_value=10, upper clip as scanpy 1.8.2) -> PCA(100, svd_solver=auto, random_state=0)",
                     target_sum=prep["rna"]["target_sum"], n_train=prep["rna"]["n_train"],
                     n_validation=prep["rna"]["n_validation"], shape=prep["rna"]["shape"]),
            atac=dict(steps="highly_variable = graph node (45,464); LSI as scglue.data.lsi(n_components=100, "
                            "use_highly_variable=False, n_iter=15, random_state=0) with IDF and SVD fit on training cells",
                      zero_idf_peaks=prep["atac"]["zero_idf_peaks"], shape=prep["atac"]["shape"]),
            configure_dataset='"NB", use_highly_variable=True, use_rep=X_pca|X_lsi (+ use_obs_names=True in paired arms; '
                              'use_dsc_weight="balancing_weight" in fine-tune)'),
        model_from_real_run=dict(run_id=run, git=receipt["git"], **proc, hardware=receipt["hardware"],
                                 training=receipt["training"]),
        checks=dict(hyperparameters=hyper_ok, two_stage_with_balancing=proc_ok, graph=graph_ok),
        compliant=bool(hyper_ok and proc_ok and graph_ok),
        intentional_deviations=[
            "Paired arms (all P-*) use upstream PairedSCGLUEModel instead of SCGLUEModel, with lam_joint_cross = "
            "lam_real_cross = lam_cos = 0.02 (upstream defaults) and use_obs_names=True; required by the task.",
            "Training uses training-partition cells only (S1: 26,107 shared cells; S2: disjoint halves 13,053 RNA / "
            "13,054 ATAC); required by the task and the brief's split rules.",
            "Preprocessing is fitted on training cells and applied to validation cells (canonical rule section 3).",
            "fit(..., edge_weight='weight', edge_sign='sign') is not passed: scglue 0.4.1 SCGLUEModel.fit has no such "
            "keywords and reads the 'weight'/'sign' edge attributes itself (scglue/models/data.py graph2triplet); "
            "behaviour identical.",
            "scale(max_value=10) clips the upper side only, reproducing scanpy 1.8.2 used by the thesis environment "
            "(scanpy 1.11 in the wheelhouse would also clip at -10).",
            "Software: wheelhouse torch 2.5.1 / scanpy 1.11.5 / anndata 0.11.4 / numpy 2.1.1 instead of the thesis "
            "conda env (policy forbids conda).",
        ],
    )
    out = HERE / "config_check.json"
    out.write_text(json.dumps(check, indent=1, default=str))
    print(f"compliant={check['compliant']} -> {out}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "S1_U_s0")
