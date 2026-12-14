"""Collect receipts -> results_summary.csv (+ per-arm aggregate and figures).

Usage: python -m thesis_exp.pairprecision.summarize [--smoke]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import data as D
from .evaluate import METRICS
from .pairing import ARMS_S1, ARMS_S2

HERE = Path(__file__).resolve().parent
ORDER = ["P-exact", "P-k10", "P-k50", "P-k200", "P-type", "P-leiden-2", "P-leiden-1", "P-leiden-0.5", "P-random", "U"]
DIAG = ["n_pairs", "coverage", "frac_exact", "frac_same_type", "mean_dist_partner_to_true",
        "mean_dist_rna_to_partner", "mean_dist_true_to_random_ref"]


def collect(smoke: bool, runs: str = "runs_canonical") -> pd.DataFrame:
    rows = []
    for rp in sorted((D.out_root() / runs).glob("*/receipt.json")):
        r = json.loads(rp.read_text())
        if r.get("status") != "complete" or r["run_id"].endswith("_smoke") != smoke:
            continue
        cfg = json.loads((rp.parent / "config_resolved.json").read_text())
        tr = r.get("training", {})
        rows.append(dict(
            run_id=r["run_id"], setting=r["setting"], arm=r["arm"], seed=r["seed"],
            lam_cross=cfg.get("lam_cross"), commit=r["git"]["commit"][:10], dirty=r["git"]["dirty"],
            config_sha256=r["config_sha256"][:16], wall_min=r["wall_seconds"] / 60,
            gpu=r["hardware"].get("gpu"),
            pre_epochs=tr.get("pretrain", {}).get("epochs_run"),
            pre_restored=tr.get("pretrain", {}).get("restored_checkpoint_epoch"),
            ft_epochs=tr.get("fine-tune", {}).get("epochs_run"),
            ft_restored=tr.get("fine-tune", {}).get("restored_checkpoint_epoch"),
            **{k: r["pairing_diagnostics"].get(k) for k in DIAG},
            **{k: r["validation_metrics"][k] for k in METRICS}))
    return pd.DataFrame(rows)


def add_contrasts(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    key = ["setting", "seed"]
    base = df[(df.arm == "U")].set_index(key)
    ceil = df[(df.arm == "P-exact") & df.lam_cross.isna()].set_index(key)
    out = []
    for _, r in df.iterrows():
        k = (r.setting, r.seed)
        r = r.copy()
        if k in base.index:
            for m in ("foscttm", "mean_average_precision"):
                r[f"d_{m}_vs_U"] = r[m] - base.loc[k, m]
            if k in ceil.index:
                gap = base.loc[k, "foscttm"] - ceil.loc[k, "foscttm"]
                # S2 has no exact arm: recovered fraction uses the S1 ceiling of the same seed
                r["recovered_fraction"] = (base.loc[k, "foscttm"] - r.foscttm) / gap if gap else np.nan
            elif ("S1", r.seed) in ceil.index and r.setting == "S2":
                r["recovered_fraction_vs_S1_gap"] = np.nan  # not defined (different training data)
        out.append(r)
    return pd.DataFrame(out)


def aggregate(df: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in ["foscttm", "mean_average_precision", "d_foscttm_vs_U", "d_mean_average_precision_vs_U",
                        "recovered_fraction", *METRICS, "frac_exact", "frac_same_type", "coverage",
                        "mean_dist_partner_to_true"] if c in df]
    cols = list(dict.fromkeys(cols))
    g = df.groupby(["setting", "arm", df.lam_cross.fillna(-1).rename("lam")])[cols]
    agg = g.agg(["mean", "std", "count"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    return agg.reset_index()


def plot(df: pd.DataFrame, figdir: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figdir.mkdir(parents=True, exist_ok=True)
    for setting, arms in (("S1", ARMS_S1), ("S2", ARMS_S2)):
        sub = df[(df.setting == setting) & df.lam_cross.isna()]
        if sub.empty:
            continue
        order = [a for a in ORDER if a in set(sub.arm)]
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        for ax, m, lab in ((axes[0], "foscttm", "FOSCTTM (lower is better)"),
                           (axes[1], "mean_average_precision", "MAP (higher is better)")):
            for i, a in enumerate(order):
                v = sub[sub.arm == a].sort_values("seed")
                ax.scatter(np.full(len(v), i), v[m], s=18, color="#4C72B0", alpha=.8, zorder=3)
                ax.errorbar(i, v[m].mean(), yerr=v[m].std() if len(v) > 1 else 0, fmt="_", color="k",
                            markersize=16, capsize=4, zorder=4)
            if "U" in order:
                ax.axhline(sub[sub.arm == "U"][m].mean(), color="#C44E52", ls="--", lw=1, label="U mean")
                ax.legend(frameon=False, fontsize=8)
            ax.set_xticks(range(len(order)))
            ax.set_xticklabels(order, rotation=45, ha="right")
            ax.set_ylabel(lab)
            ax.spines[["top", "right"]].set_visible(False)
        fig.suptitle(f"{setting}: validation metrics vs pairing resolution (dots = seeds, bar = mean ± SD)")
        fig.tight_layout()
        fig.savefig(figdir / f"{setting}_foscttm_map_by_resolution.png", dpi=130)
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--legacy", action="store_true", help="non-canonical runs in outputs/runs (sensitivity only)")
    a = ap.parse_args()
    df = add_contrasts(collect(a.smoke, "runs" if a.legacy else "runs_canonical"))
    tag = ("_legacy_noncanonical" if a.legacy else "") + ("_smoke" if a.smoke else "")
    if df.empty:
        print("no complete runs")
        return
    df = df.sort_values(["setting", "arm", "seed"])
    df.to_csv(HERE / f"results_summary{tag}.csv", index=False, float_format="%.6g")
    aggregate(df).to_csv(HERE / f"results_aggregate{tag}.csv", index=False, float_format="%.6g")
    plot(df, D.out_root() / f"figures{tag}")
    print(df[["run_id", "foscttm", "mean_average_precision", "frac_exact", "frac_same_type", "coverage"]]
          .to_string(index=False))


if __name__ == "__main__":
    main()
