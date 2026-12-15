#!/usr/bin/env python
r"""
Per-run diagnostics (results_diagnostics.csv) and report figures for the canonical grid.

``type_match_cells`` is a POST-HOC descriptive diagnostic (not pre-registered): the fraction of validation
cells whose cell type has its own type as the nearest ATAC centroid (cosine; types with >= 10 cells). It
separates "cell types matched to the wrong partner" from "noisy but correct overlay" when FOSCTTM is high.

Usage: python figures.py   (after summarize.py)
"""
import pathlib

import anndata as ad
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
OUT = pathlib.Path("/scratch/paa40/glue_thesis_exp/ablation2x2/outputs")
DOCS = HERE.parents[1] / "docs" / "thesis_exp" / "figures"
BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
PANELS = [("shareseq", "S1", "SHARE-seq, S1 (same cells)"), ("shareseq", "S2", "SHARE-seq, S2 (disjoint halves)"),
          ("pbmc", "S1", "PBMC, S1 (same cells)")]
NAMES = {"C1": "MP on\nNLL on\noriginal", "C2": "MP off\nNLL on\noriginal", "C3": "MP on\nNLL off\noriginal",
         "C4": "MP off\nNLL off\noriginal", "C5": "MP on\nNLL on\nrewired", "C6": "MP off\nNLL on\nrewired"}


def unit(z):
    return z / np.linalg.norm(z, axis=1, keepdims=True)


def diagnostics(df):
    labels = {ds: ad.read_h5ad(OUT / "inputs" / ds / "rna.h5ad", backed="r").obs["cell_type"].astype(str)
              for ds in df.dataset.unique()}
    rows = []
    for _, r in df.iterrows():
        d = OUT / "canonical" / r.run_id
        z = np.load(d / "latents_val.npz")
        y = labels[r.dataset].loc[z["cell_id"]].to_numpy()
        types, n = np.unique(y, return_counts=True)
        types, n = types[n >= 10], n[n >= 10]
        a, b = (unit(np.stack([unit(z[k])[y == t].mean(0) for t in types])) for k in ("rna", "atac"))
        ok = (a @ b.T).argmax(1) == np.arange(len(types))
        ep = pd.read_csv(d / "epochs.csv")
        pre, ft = ep[ep.stage == "pretrain"], ep[ep.stage == "fine-tune"]
        g = pre.val_g_nll.to_numpy()
        rows.append(dict(run_id=r.run_id, dataset=r.dataset, setting=r.setting, condition=r.condition, seed=r.seed,
                         types_matched=int(ok.sum()), types_total=len(types),
                         type_match_cells=float(n[ok].sum() / n.sum()),
                         pretrain_g_nll_within_1pct_epoch=int(np.argmax(g <= 1.01 * g.min()) + 1),
                         ft_val_dsc_first=float(ft.val_dsc_loss.iloc[0]),
                         ft_val_dsc_mean=float(ft.val_dsc_loss.mean()),
                         ft_val_dsc_last5=float(ft.val_dsc_loss.iloc[-5:].mean()),
                         ft_train_dsc_last5=float(ft.train_dsc_loss.iloc[-5:].mean())))
    return pd.DataFrame(rows)


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def dots(df, rows, name, title):
    fig, axes = plt.subplots(len(rows), 3, figsize=(11, 3.1 * len(rows) + 0.5), sharey="row", squeeze=False,
                             gridspec_kw=dict(width_ratios=[6, 6, 4]), layout="constrained")
    for i, (m, ylab, ref) in enumerate(rows):
        for j, (ds, s, ttl) in enumerate(PANELS):
            ax, sub = axes[i, j], df[(df.dataset == ds) & (df.setting == s)]
            conds = sorted(sub.condition.unique())
            for x, c in enumerate(conds):
                v = sub[sub.condition == c].sort_values("seed")
                ax.hlines(v[m].mean(), x - 0.28, x + 0.28, color=INK, lw=2)
                ax.scatter(x + (v.seed - 1) * 0.14, v[m], s=46, color=BLUE, edgecolor="white", lw=1, zorder=3)
            if ref is not None:
                ax.axhline(ref, color=MUTED, lw=1, ls=(0, (4, 3)))
                ax.text(-0.5, ref, "chance", color=MUTED, fontsize=8, ha="left", va="bottom")
            ax.set_xticks(range(len(conds)), [f"{c}\n{NAMES[c]}" if i == len(rows) - 1 else c for c in conds])
            ax.set_xlim(-0.6, len(conds) - 0.4)
            style(ax)
            if i == 0:
                ax.set_title(ttl, fontsize=10, color=INK, loc="left")
            if j == 0:
                ax.set_ylabel(ylab, fontsize=9, color=INK)
    fig.suptitle(title, fontsize=11, color=INK, x=0.01, ha="left")
    save(fig, name)


def curves():
    fig, axes = plt.subplots(2, 3, figsize=(11, 5.8), sharey="row", layout="constrained")
    for j, seed in enumerate((0, 1, 2)):
        for c, col in (("C1", BLUE), ("C2", ORANGE)):
            ep = pd.read_csv(OUT / "canonical" / f"shareseq_S1_{c}_seed{seed}" / "epochs.csv")
            for i, (st, m) in enumerate((("pretrain", "val_g_nll"), ("fine-tune", "val_dsc_loss"))):
                g = ep[ep.stage == st]
                lab = "C1 (message passing on)" if c == "C1" else "C2 (message passing off)"
                axes[i, j].plot(g.epoch, g[m], color=col, lw=2, label=lab)
        axes[0, j].set_title(f"seed {seed}", fontsize=10, color=INK, loc="left")
        axes[1, j].axhline(np.log(2), color=MUTED, lw=1, ls=(0, (4, 3)))
        axes[1, j].set_xlabel("epoch", fontsize=9, color=INK)
        for i in (0, 1):
            style(axes[i, j])
    axes[1, 2].text(axes[1, 2].get_xlim()[1], np.log(2), "ln 2", color=MUTED, fontsize=8, va="bottom", ha="right")
    axes[0, 0].set_ylabel("graph NLL (pretrain)", fontsize=9, color=INK)
    axes[1, 0].set_ylabel("discriminator loss (fine-tune)", fontsize=9, color=INK)
    axes[0, 2].legend(frameon=False, fontsize=8, labelcolor=INK)
    fig.suptitle("SHARE-seq S1, internal validation split: C1 vs C2", fontsize=11, color=INK, x=0.01, ha="left")
    save(fig, "ablation2x2_c1_vs_c2_curves.png")


def save(fig, name):
    for d in (DOCS, OUT / "figures"):
        d.mkdir(parents=True, exist_ok=True)
        fig.savefig(d / name, dpi=150, facecolor="white")
    plt.close(fig)


def main():
    df = pd.read_csv(HERE / "results_summary.csv")
    diag = diagnostics(df)
    diag.to_csv(HERE / "results_diagnostics.csv", index=False)
    dots(df, [("foscttm", "FOSCTTM (lower is better)", 0.5)], "ablation2x2_foscttm.png",
         "Validation FOSCTTM: dots are seeds 0, 1, 2 (left to right), bars are means. MP = message passing, NLL = graph likelihood")
    dots(df, [("mean_average_precision", "Cell-type MAP", None),
              ("neighbor_conservation", "Neighbor conservation", None)], "ablation2x2_secondary.png",
         "Secondary validation metrics (higher is better): dots are seeds, bars are means. MP = message passing, NLL = graph likelihood")
    curves()


if __name__ == "__main__":
    main()
