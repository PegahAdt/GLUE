"""Collect receipts + analysis outputs into results_summary.csv, per-seed tables and figures.

Usage: python summarize.py --runs-root RUNS --analysis ANALYSIS_DIR
Writes: thesis_exp/heldout/results_summary.csv, thesis_exp/heldout/results/*.csv,
        figures (PNG) in ANALYSIS_DIR/figures and small copies in docs/thesis_exp/heldout_figures/.
"""
import argparse
import glob
import json
import pathlib
import shutil
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import common  # noqa: E402
import evaluate_scores as es  # noqa: E402

METRICS = ["mean_average_precision", "normalized_mutual_info", "avg_silhouette_width", "graph_connectivity",
           "seurat_alignment_score", "avg_silhouette_width_batch", "neighbor_conservation", "foscttm"]
SERIES = [("S_heldout", "#257de0", "o"), ("S_insample", "#f47230", "s"), ("distance", "#00b894", "^"),
          ("metacell_corr", "#f2a600", "D")]


def integration(runs_root):
    rows = []
    for f in sorted(glob.glob(f"{runs_root}/pbmc*_seed*/receipt.json")):
        r = json.load(open(f))
        name = pathlib.Path(f).parent.name
        prefix, part, seed = name.split("_")
        rows.append(dict(run=name, graph="original" if prefix == "pbmc" else "corrupted",
                         model="full" if part == "full" else "fold", fold=r["fold"], seed=r["seed"],
                         commit=r["commit"][:8], dirty=r["dirty"], wall_min=r["wall_seconds"] / 60,
                         pretrain_epochs=r["epochs_run"]["pretrain"], finetune_epochs=r["epochs_run"]["finetune"],
                         pretrain_es_epoch=r["early_stopping_epoch"]["pretrain"],
                         finetune_es_epoch=r["early_stopping_epoch"]["finetune"],
                         **r["validation_metrics"]))
    df = pd.DataFrame(rows)
    full = df[df["model"] == "full"].set_index(["graph", "seed"])[METRICS]
    d = df[df["model"] == "fold"].copy()
    for m in METRICS:
        d[f"d_{m}"] = d[m].to_numpy() - full.loc[list(zip(d["graph"], d["seed"])), m].to_numpy()
    return df, d


def per_seed_scores(scores_csv, seeds):
    df = pd.read_csv(scores_csv)
    df["dist_bin"] = common.dist_bin(df["dist"]).astype(str)
    rows = []
    for label in ("pchic", "eqtl"):
        sub = es.eligible(df, label)
        for s in seeds:
            cols = [f"S_heldout_seed{s}", f"S_insample_seed{s}"]
            t = es.stat_table(sub, label, cols)
            t["seed"] = s
            t["score"] = t["score"].str.replace(f"_seed{s}", "", regex=False)
            rows.append(t.assign(label=label))
    t = pd.concat(rows)
    w = t.pivot_table(index=["label", "stratum", "seed"], columns="score", values="auroc").reset_index()
    w["heldout_minus_insample"] = w["S_heldout"] - w["S_insample"]
    return t, w


def ci_plot(tab, title, path, label_col=None, label_val=None, strata=None):
    sub = tab if label_col is None else tab[tab[label_col] == label_val]
    strata = strata or ["overall"] + [f"bin {b}" for b in common.DIST_LABELS] + ["within-gene"]
    strata = [s for s in strata if s in set(sub["stratum"]) and sub.loc[sub["stratum"] == s, "auroc"].notna().any()]
    series = [s for s in SERIES if s[0] in set(sub["score"])]
    fig, ax = plt.subplots(figsize=(1.3 * len(strata) + 2, 3.6), dpi=150)
    off = np.linspace(-0.27, 0.27, len(series))
    for (name, color, marker), o in zip(series, off):
        r = sub[sub["score"] == name].set_index("stratum").reindex(strata)
        x = np.arange(len(strata)) + o
        ax.errorbar(x, r["auroc"], yerr=[r["auroc"] - r["auroc_lo"], r["auroc_hi"] - r["auroc"]],
                    fmt=marker, color=color, ms=6, lw=1.5, capsize=0, label=name,
                    markeredgecolor="white", markeredgewidth=1)
    ax.axhline(0.5, color="#999999", lw=1, ls="--", zorder=0)
    ax.text(-0.45, 0.503, "chance", color="#666666", fontsize=8, ha="left", va="bottom")
    ax.set_xticks(range(len(strata)))
    ax.set_xticklabels([s.replace("bin ", "") for s in strata], fontsize=8, color="#191919")
    ax.set_ylabel("AUROC (95% CI, bootstrap over genes)", fontsize=8, color="#191919")
    ax.set_title(title, fontsize=10, color="#191919", loc="left")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#bbbbbb")
    ax.tick_params(colors="#666666", labelsize=8)
    ax.grid(axis="y", color="#eeeeee", lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8, ncol=len(series), loc="upper left", bbox_to_anchor=(0, -0.12))
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-root", type=pathlib.Path, default=common.OUT / "runs")
    ap.add_argument("--analysis", type=pathlib.Path, default=common.OUT / "analysis" / "main")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    a = ap.parse_args()
    res = common.HERE / "results"
    res.mkdir(exist_ok=True)
    figd = a.analysis / "figures"
    figd.mkdir(parents=True, exist_ok=True)
    docfig = common.REPO / "docs" / "thesis_exp" / "heldout_figures"
    docfig.mkdir(parents=True, exist_ok=True)

    integ, d = integration(a.runs_root)
    integ.to_csv(res / "integration_per_run.csv", index=False)
    agg = integ.groupby(["graph", "model"])[METRICS].agg(["mean", "std"]).round(4)
    agg.columns = [f"{m}_{s}" for m, s in agg.columns]
    agg.reset_index().to_csv(res / "integration_mean_sd.csv", index=False)
    dd = d.groupby(["graph", "seed"])[[f"d_{m}" for m in METRICS]].mean().round(4).reset_index()
    dd.to_csv(res / "integration_fold_minus_full_per_seed.csv", index=False)

    long = []
    for _, r in integ.iterrows():
        for m in METRICS:
            long.append(dict(section="integration", label=r["graph"], stratum=r["run"], score=r["model"],
                             metric=m, value=r[m], lo=np.nan, hi=np.nan, seed=r["seed"]))
    s3 = a.analysis / "step3_metrics.csv"
    if s3.exists():
        t3 = pd.read_csv(s3)
        dif3 = pd.read_csv(a.analysis / "step3_diffs.csv")
        t3.to_csv(res / "step3_metrics.csv", index=False)
        dif3.to_csv(res / "step3_diffs.csv", index=False)
        for lab in ("pchic", "eqtl"):
            ci_plot(t3, f"{'pcHi-C (>= 10 kb)' if lab == 'pchic' else 'GTEx whole-blood eQTL'}: "
                    f"scores vs external truth", figd / f"step3_{lab}_auroc.png", "label", lab)
        for _, r in t3.iterrows():
            for m in ("auroc", "auprc"):
                long.append(dict(section="step3", label=r["label"], stratum=r["stratum"], score=r["score"],
                                 metric=m, value=r[m], lo=r.get(f"{m}_lo"), hi=r.get(f"{m}_hi"), seed="mean",
                                 n=r["n"], pos=r["pos"], pos_rate=r["pos_rate"]))
        for _, r in dif3.iterrows():
            long.append(dict(section="step3_diff", label=r["label"], stratum=r["stratum"], score=r["comparison"],
                             metric=r["metric"], value=r["diff"], lo=r["lo"], hi=r["hi"], seed="mean"))
        ps, psw = per_seed_scores(a.analysis / "scores_pbmc.csv", a.seeds)
        ps.to_csv(res / "step3_per_seed.csv", index=False)
        psw.to_csv(res / "step3_per_seed_heldout_vs_insample.csv", index=False)
        for _, r in ps.iterrows():
            long.append(dict(section="step3_per_seed", label=r["label"], stratum=r["stratum"], score=r["score"],
                             metric="auroc", value=r["auroc"], lo=np.nan, hi=np.nan, seed=r["seed"]))
    s4 = a.analysis / "step4_metrics.csv"
    if s4.exists():
        t4 = pd.read_csv(s4)
        dif4 = pd.read_csv(a.analysis / "step4_diffs.csv")
        t4.to_csv(res / "step4_metrics.csv", index=False)
        dif4.to_csv(res / "step4_diffs.csv", index=False)
        ps4 = pd.read_csv(a.analysis / "step4_per_seed.csv")
        ps4.to_csv(res / "step4_per_seed.csv", index=False)
        for _, r in ps4.iterrows():
            for sc in ("S_heldout", "S_insample"):
                long.append(dict(section="step4_per_seed", label=r["subset"], stratum=r["stratum"], score=sc,
                                 metric="auroc", value=r[sc], lo=np.nan, hi=np.nan, seed=r["seed"]))
        for sub in ("all", "decoy_peak_previously_modelled"):
            ci_plot(t4, f"Original vs inserted decoy relationships ({sub.replace('_', ' ')})",
                    figd / f"step4_{sub}_auroc.png", "subset", sub)
        for _, r in t4.iterrows():
            for m in ("auroc", "auprc"):
                long.append(dict(section="step4", label=r["subset"], stratum=r["stratum"], score=r["score"],
                                 metric=m, value=r[m], lo=r.get(f"{m}_lo"), hi=r.get(f"{m}_hi"), seed="mean",
                                 n=r["n"], pos=r["pos"], pos_rate=r["pos_rate"]))
        for _, r in dif4.iterrows():
            long.append(dict(section="step4_diff", label=r["subset"], stratum=r["stratum"], score=r["comparison"],
                             metric=r["metric"], value=r["diff"], lo=r["lo"], hi=r["hi"], seed="mean"))
    pd.DataFrame(long).to_csv(common.HERE / "results_summary.csv", index=False)
    for p in figd.glob("*.png"):
        if p.stat().st_size < 500_000:
            shutil.copy(p, docfig / p.name)
    print(agg.to_string())
    print(dd.to_string(index=False))


if __name__ == "__main__":
    main()
