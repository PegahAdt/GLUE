#!/usr/bin/env python
r"""
Collect ablation2x2 runs into results_summary.csv (+ per-seed deltas vs the
matched C1 baseline, aggregate mean/SD, and C1-vs-C2 convergence diagnostics).

Usage: python summarize.py [--runs-dir DIR] [--tag runs|smoke]
"""
import argparse
import json
import pathlib

import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
OUT = pathlib.Path("/scratch/paa40/glue_thesis_exp/ablation2x2/outputs")
METRICS = ["foscttm", "mean_average_precision", "normalized_mutual_info", "avg_silhouette_width",
           "avg_silhouette_width_batch", "graph_connectivity", "neighbor_conservation",
           "seurat_alignment_score", "probe_nll_pos", "probe_nll_neg", "probe_nll_balanced", "probe_auroc"]


def restored_epoch(stage_dir):
    r"""
    Epoch restored by EarlyStopping = latest checkpoint kept in the stage's directory. Read from disk because
    receipts written at commit baead07 store pretrain's epoch for the fine-tune stage (logging bug, see report).
    """
    ck = [int(p.stem.split("_")[1]) for p in stage_dir.glob("checkpoint_*.pt")]
    return max(ck) if ck else None


def collect(runs_dir):
    rows = []
    for rdir in sorted(p for p in runs_dir.iterdir() if p.is_dir()):
        rec_p, met_p = rdir / "receipt.json", rdir / "metrics.json"
        if not rec_p.exists():
            continue
        rec = json.loads(rec_p.read_text())
        cfg = json.loads((rdir / "resolved_config.json").read_text())
        row = dict(run_id=cfg["run_id"], dataset=cfg["dataset"], setting=cfg["setting"],
                   condition=cfg["condition"], seed=cfg["seed"], message_passing=cfg["message_passing"],
                   graph_nll_weight=cfg["graph_nll_weight"], graph=cfg["graph"], status=rec.get("status"),
                   failure=rec.get("failure"), commit=rec["git"]["commit"][:10], dirty=rec["git"]["dirty"],
                   config_sha256=rec["config_sha256"][:12], fit_seconds=rec.get("fit_seconds"),
                   gpu=rec.get("hardware", {}).get("gpu"), epochs_run=rec.get("epochs_run"),
                   early_stopping_epoch=restored_epoch(rdir / "train" / "fine-tune"))
        for s, info in (rec.get("stages") or {}).items():
            row[f"{s}_epochs_run"] = info.get("epochs_run")
            row[f"{s}_restored_epoch"] = restored_epoch(rdir / "train" / s)
        if met_p.exists():
            met = json.loads(met_p.read_text())
            row.update({k: met.get(k) for k in METRICS})
        ep_p = rdir / "epochs.csv"
        if ep_p.exists():
            ep = pd.read_csv(ep_p)
            ft = ep[ep.stage == "fine-tune"]
            if len(ft):
                row["ft_final_val_dsc_loss"] = float(ft.val_dsc_loss.iloc[-1])
                row["ft_final_val_g_nll"] = float(ft.val_g_nll.iloc[-1])
                row["ft_final_val_vae_loss"] = float(ft.val_vae_loss.iloc[-1])
        rows.append(row)
    return pd.DataFrame(rows)


def deltas(df):
    ok = df[df.status == "completed"]
    base = ok[ok.condition == "C1"].set_index(["dataset", "setting", "seed"])
    out = []
    for _, r in ok[ok.condition != "C1"].iterrows():
        key = (r.dataset, r.setting, r.seed)
        if key not in base.index:
            continue
        d = dict(dataset=r.dataset, setting=r.setting, condition=r.condition, seed=r.seed)
        for m in METRICS:
            if pd.notna(r.get(m)) and pd.notna(base.loc[key].get(m)):
                d[f"delta_{m}"] = r[m] - base.loc[key][m]
        out.append(d)
    return pd.DataFrame(out)


def aggregate(df):
    ok = df[df.status == "completed"]
    g = ok.groupby(["dataset", "setting", "condition"])
    agg = g[METRICS + ["epochs_run", "fit_seconds"]].agg(["mean", "std", "count"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    return agg.reset_index()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="canonical",
                    choices=["canonical", "smoke_canonical", "runs", "smoke"])  # runs/smoke = non-canonical
    args = ap.parse_args()
    df = collect(OUT / args.tag)
    if df.empty:
        print("no runs")
        return
    suffix = {"canonical": "", "smoke_canonical": "_smoke", "runs": "_noncanonical_fitSCGLUE",
              "smoke": "_smoke_noncanonical_fitSCGLUE"}[args.tag]
    df.to_csv(HERE / f"results_summary{suffix}.csv", index=False)
    deltas(df).to_csv(HERE / f"results_deltas_vs_C1{suffix}.csv", index=False)
    aggregate(df).to_csv(HERE / f"results_aggregate{suffix}.csv", index=False)
    cols = ["run_id", "status", "epochs_run", "fit_seconds", "foscttm", "mean_average_precision", "probe_auroc"]
    print(df[cols].to_string(index=False))


if __name__ == "__main__":
    main()
