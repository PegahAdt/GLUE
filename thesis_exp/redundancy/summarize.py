r"""
Collect the per-step outputs into ``thesis_exp/redundancy/results_summary.csv``
(long format: step, item, metric, value) and copy small tables into
``thesis_exp/redundancy/results/`` for committing.

Usage: python -m thesis_exp.redundancy.summarize --root OUT_ROOT
"""

import argparse
import json
import shutil
from pathlib import Path

import pandas as pd

from . import core

SMALL = {
    "checkpoint_gcn_seed0": ["receipt.json", "validation_metrics.json", "config.resolved.json"],
    "certify_seed0": ["certificates.csv", "invertibility.csv", "graph_structure.json", "step3.json",
                      "receipt.json", "certificate_losses_per_batch.csv"],
    "stationarity_seed0": ["stationarity_summary.json", "snr_quantiles.csv", "receipt.json"],
    "stationarity_seed0_K2000_eval": ["stationarity_summary.json", "snr_quantiles.csv", "receipt.json"],
    "stationarity_seed0_K2000_train": ["stationarity_summary.json", "snr_quantiles.csv", "receipt.json"],
    "rotation_seed0": ["rotation_summary.json", "receipt.json"],
    "dynamics_seed0": ["dynamics.csv", "dynamics_loc_divergence.png", "receipt.json"],
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    a = p.parse_args()
    root = Path(a.root)
    dest = core.HERE / "results"
    rows = []

    def add(step, item, metric, value):
        rows.append(dict(step=step, item=item, metric=metric, value=value))

    for run, files in SMALL.items():
        for f in files:
            src = root / run / f
            if src.exists():
                (dest / run).mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dest / run / f)
    ck = root / "checkpoint_gcn_seed0" / "validation_metrics.json"
    if ck.exists():
        for k, v in json.loads(ck.read_text()).items():
            add("2_checkpoint", "gcn_seed0_validation", k, v)
    c = root / "certify_seed0"
    if (c / "step3.json").exists():
        for k, v in json.loads((c / "step3.json").read_text()).items():
            add("3_A0", "A_0", k, v)
    if (c / "invertibility.csv").exists():
        for _, r in pd.read_csv(c / "invertibility.csv").iterrows():
            for k in ("splu_ok", "nullity", "min_singular_value", "cond1_est", "min_abs_diag_U",
                      "n_vertices_in_singular_components"):
                if k in r and pd.notna(r[k]):
                    add("4_invertibility", r["matrix"], k, r[k])
    if (c / "certificates.csv").exists():
        for _, r in pd.read_csv(c / "certificates.csv").iterrows():
            for k in ("loc_rel", "std_rel", "maxrel_d_vae_loss", "maxrel_d_g_nll", "maxrel_d_x_rna_nll",
                      "maxrel_d_x_atac_nll", "R_frob_ratio", "H_residual_rel",
                      "n_vertices_H_unreachable", "pass_locstd"):
                if k in r and pd.notna(r[k]):
                    add("5_certificate", f"{r['case']}/{r['precision']}", k, r[k])
    for run in ("stationarity_canon_seed0", "stationarity_canon_seed0_K2000_eval", "stationarity_canon_seed0_K2000_train", "stationarity_seed0", "stationarity_seed0_K2000_eval", "stationarity_seed0_K2000_train"):
        s = root / run / "stationarity_summary.json"
        if not s.exists():
            continue
        for grp, d in json.loads(s.read_text()).items():
            if isinstance(d, dict) and "null_median_snr" in d:
                for k in ("median_snr", "frac_snr_gt3", "null_median_snr", "null_frac_snr_gt3", "rms_mean", "n"):
                    add(f"7_{run}", grp, k, d[k])
            elif isinstance(d, dict):
                for k, v in d.items():
                    if not isinstance(v, str):
                        add(f"7_{run}", grp, k, v)
            else:
                add(f"7_{run}", "meta", grp, d)
    r = root / "rotation_seed0" / "rotation_summary.json"
    if r.exists():
        for var, d in json.loads(r.read_text()).items():
            if isinstance(d, dict):
                for term, m in d.items():
                    add("8_rotation", var, f"{term}/max_rel_diff", m["max_rel_diff"])
    dy = root / "dynamics_seed0" / "dynamics.csv"
    if dy.exists():
        last = pd.read_csv(dy).iloc[-1]
        for k in ("step", "loc_div_rel", "A_move_rel", "B_move_rel"):
            add("6_dynamics", "final", k, last[k])
    pd.DataFrame(rows).to_csv(core.HERE / "results_summary.csv", index=False)
    print(pd.DataFrame(rows).to_string())


if __name__ == "__main__":
    main()
