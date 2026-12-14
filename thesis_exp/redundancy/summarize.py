r"""
Collect the per-step outputs into ``thesis_exp/redundancy/results_summary.csv``
(long format: variant, step, item, metric, value) and copy small tables into
``thesis_exp/redundancy/results/`` for committing.

variant = "canonical" (primary; canonical GLUE configuration) or
          "expJ_noncanonical" (sensitivity; Experiment J inputs + fit_SCGLUE).

Usage: python -m thesis_exp.redundancy.summarize --root OUT_ROOT
"""

import argparse
import json
import shutil
from pathlib import Path

import pandas as pd

from . import core

VARIANTS = {
    "canonical": dict(checkpoint="checkpoint_canon_seed0", certify="certify_canon_seed0",
                      stationarity=["stationarity_canon_seed0", "stationarity_canon_seed0_K2000_eval",
                                    "stationarity_canon_seed0_K2000_train"],
                      rotation="rotation_canon_seed0", dynamics="dynamics_canon_seed0"),
    "expJ_noncanonical": dict(checkpoint="checkpoint_gcn_seed0", certify="certify_seed0",
                              stationarity=["stationarity_seed0", "stationarity_seed0_K2000_eval",
                                            "stationarity_seed0_K2000_train"],
                              rotation="rotation_seed0", dynamics="dynamics_seed0"),
}
FILES = {
    "checkpoint": ["receipt.json", "validation_metrics.json", "config.resolved.json", "resolved_args.json"],
    "certify": ["certificates.csv", "invertibility.csv", "graph_structure.json", "step3.json",
                "receipt.json", "certificate_losses_per_batch.csv"],
    "stationarity": ["stationarity_summary.json", "snr_quantiles.csv", "receipt.json"],
    "rotation": ["rotation_summary.json", "receipt.json"],
    "dynamics": ["dynamics.csv", "dynamics_loc_divergence.png", "receipt.json"],
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    a = p.parse_args()
    root = Path(a.root)
    dest = core.HERE / "results"
    rows = []

    for variant, runs in VARIANTS.items():
        def add(step, item, metric, value):
            rows.append(dict(variant=variant, step=step, item=item, metric=metric, value=value))

        for kind, names in runs.items():
            for run in names if isinstance(names, list) else [names]:
                for f in FILES[kind]:
                    src = root / run / f
                    if src.exists():
                        (dest / run).mkdir(parents=True, exist_ok=True)
                        shutil.copy2(src, dest / run / f)
        ck = root / runs["checkpoint"] / "validation_metrics.json"
        if ck.exists():
            for k, v in json.loads(ck.read_text()).items():
                add("2_checkpoint", "validation", k, v)
        c = root / runs["certify"]
        if (c / "step3.json").exists():
            for k, v in json.loads((c / "step3.json").read_text()).items():
                add("3_A0", "A_0", k, v)
        if (c / "invertibility.csv").exists():
            for _, r in pd.read_csv(c / "invertibility.csv").iterrows():
                for k in ("splu_ok", "nullity", "min_singular_value", "cond1_est", "min_abs_diag_U",
                          "n_vertices_in_singular_components"):
                    if k in r and pd.notna(r[k]):
                        add("4_invertibility", r["matrix"], k, r[k])
        if (c / "graph_structure.json").exists():
            for k, v in json.loads((c / "graph_structure.json").read_text())["checkpoint_isolated_pairs"].items():
                add("4_isolated_pairs", "checkpoint", k, v)
        if (c / "certificates.csv").exists():
            for _, r in pd.read_csv(c / "certificates.csv").iterrows():
                for k in ("loc_rel", "std_rel", "maxrel_d_vae_loss", "maxrel_d_g_nll", "maxrel_d_x_rna_nll",
                          "maxrel_d_x_atac_nll", "maxrel_d_g_kl", "R_frob_ratio", "H_residual_rel",
                          "n_vertices_H_unreachable", "pass_locstd"):
                    if k in r and pd.notna(r[k]):
                        add("5_certificate", f"{r['case']}/{r['precision']}", k, r[k])
        for run in runs["stationarity"]:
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
        r = root / runs["rotation"] / "rotation_summary.json"
        if r.exists():
            for var, d in json.loads(r.read_text()).items():
                if isinstance(d, dict):
                    for term, m in d.items():
                        add("8_rotation", var, f"{term}/max_rel_diff", m["max_rel_diff"])
        dy = root / runs["dynamics"] / "dynamics.csv"
        if dy.exists():
            last = pd.read_csv(dy).iloc[-1]
            for k in last.index:
                add("6_dynamics", "final", k, last[k])
    df = pd.DataFrame(rows)
    df.to_csv(core.HERE / "results_summary.csv", index=False)
    print(df.to_string())


if __name__ == "__main__":
    main()
