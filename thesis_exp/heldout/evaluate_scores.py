"""Step 3: evaluate per-relationship scores against pcHi-C and GTEx whole-blood eQTL labels.

Universe: the guidance-graph relationships of genes eligible for each label (upstream: in_pchic / in_eqtl).
pcHi-C: pairs with TSS distance < 10 kb are excluded (HindIII fragment resolution).
Metrics per score: overall AUROC/AUPRC; AUROC/AUPRC within TSS-distance bins (with positive rate); within-gene
AUROC averaged over genes with >= 1 positive and >= 1 negative. 95% CIs from bootstrap resamples over genes
(B = 1000), also for paired differences between scores.

Usage: python evaluate_scores.py SCORES.csv OUT_PREFIX [--scores ...] [--labels pchic eqtl] [--B 1000]
"""
import argparse
import pathlib
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import common  # noqa: E402


def auroc(y, s):
    y = np.asarray(y, bool)
    npos, nneg = y.sum(), (~y).sum()
    if npos == 0 or nneg == 0:
        return np.nan
    r = rankdata(s)
    return (r[y].sum() - npos * (npos + 1) / 2) / (npos * nneg)


def auprc(y, s):
    """Average precision (step-wise, as sklearn.metrics.average_precision_score; ties grouped)."""
    y = np.asarray(y, bool)
    npos = y.sum()
    if npos == 0:
        return np.nan
    order = np.argsort(-np.asarray(s), kind="mergesort")
    s_sorted, y_sorted = np.asarray(s)[order], y[order]
    tp = np.cumsum(y_sorted)
    fp = np.cumsum(~y_sorted)
    last = np.r_[np.flatnonzero(np.diff(s_sorted) != 0), len(s_sorted) - 1]  # end of each tie group
    tp, fp = tp[last], fp[last]
    prec = tp / (tp + fp)
    rec = tp / npos
    return float(np.sum(np.diff(np.r_[0, rec]) * prec))


def gene_aurocs(df, label, score):
    out = {}
    for g, sub in df.groupby("gene"):
        y = sub[label].to_numpy()
        if 0 < y.sum() < len(y):
            out[g] = auroc(y, sub[score].to_numpy())
    return pd.Series(out, dtype=float)


def stat_table(df, label, scores):
    """Point estimates for every stratum."""
    rows = []
    strata = [("overall", df)] + [(f"bin {b}", df[df["dist_bin"] == b]) for b in common.DIST_LABELS]
    for name, sub in strata:
        y = sub[label].to_numpy()
        for s in scores:
            rows.append(dict(stratum=name, score=s, n=len(sub), pos=int(y.sum()),
                             pos_rate=float(y.mean()) if len(y) else np.nan,
                             auroc=auroc(y, sub[s].to_numpy()) if len(y) else np.nan,
                             auprc=auprc(y, sub[s].to_numpy()) if len(y) else np.nan))
    for s in scores:
        ga = gene_aurocs(df, label, s)
        rows.append(dict(stratum="within-gene", score=s, n=len(ga), pos=np.nan, pos_rate=np.nan,
                         auroc=float(ga.mean()) if len(ga) else np.nan, auprc=np.nan))
    return pd.DataFrame(rows)


def bootstrap(df, label, scores, B=1000, seed=0):
    genes = np.array(sorted(df["gene"].unique()))
    idx_by_gene = df.groupby("gene").indices
    ga = {s: gene_aurocs(df, label, s) for s in scores}
    rng = np.random.default_rng(seed)
    recs = []
    bins = df["dist_bin"].astype(str).to_numpy()
    y_all = df[label].to_numpy()
    S = {s: df[s].to_numpy() for s in scores}
    for b in range(B):
        gs = rng.choice(genes, len(genes), replace=True)
        idx = np.concatenate([idx_by_gene[g] for g in gs])
        y = y_all[idx]
        for s in scores:
            sv = S[s][idx]
            recs.append((b, "overall", s, auroc(y, sv), auprc(y, sv)))
            for bl in common.DIST_LABELS:
                m = bins[idx] == bl
                if m.any():
                    recs.append((b, f"bin {bl}", s, auroc(y[m], sv[m]), auprc(y[m], sv[m])))
            w = ga[s].reindex(gs).dropna()
            recs.append((b, "within-gene", s, float(w.mean()) if len(w) else np.nan, np.nan))
    return pd.DataFrame(recs, columns=["b", "stratum", "score", "auroc", "auprc"])


def summarize(point, boots, comparisons):
    q = boots.groupby(["stratum", "score"])[["auroc", "auprc"]].quantile([0.025, 0.975]).unstack()
    q.columns = [f"{m}_{'lo' if p == 0.025 else 'hi'}" for m, p in q.columns]
    tab = point.merge(q.reset_index(), on=["stratum", "score"], how="left")
    diffs = []
    wide = boots.pivot_table(index=["b", "stratum"], columns="score", values=["auroc", "auprc"])
    for a, b in comparisons:
        for m in ("auroc", "auprc"):
            if (m, a) not in wide or (m, b) not in wide:
                continue
            d = (wide[(m, a)] - wide[(m, b)]).groupby(level="stratum")
            pt = point.pivot_table(index="stratum", columns="score", values=m)
            for st, ser in d:
                ser = ser.dropna()
                if not len(ser):
                    continue
                diffs.append(dict(stratum=st, comparison=f"{a} - {b}", metric=m,
                                  diff=float(pt.loc[st, a] - pt.loc[st, b]),
                                  lo=float(ser.quantile(0.025)), hi=float(ser.quantile(0.975)),
                                  frac_boot_gt0=float((ser > 0).mean())))
    return tab, pd.DataFrame(diffs)


def eligible(df, label):
    flag = "in_pchic" if label == "pchic" else "in_eqtl"
    sub = df[df[flag].astype(bool)].copy()
    if label == "pchic":
        sub = sub[sub["dist"] >= 10_000]
    sub[label] = sub[label].astype(bool)
    return sub.reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scores_csv", type=pathlib.Path)
    ap.add_argument("out_prefix", type=pathlib.Path)
    ap.add_argument("--scores", nargs="+",
                    default=["S_heldout", "S_insample", "distance", "metacell_corr", "random"])
    ap.add_argument("--labels", nargs="+", default=["pchic", "eqtl"])
    ap.add_argument("--B", type=int, default=1000)
    args = ap.parse_args()
    df = pd.read_csv(args.scores_csv)
    df["dist_bin"] = common.dist_bin(df["dist"]).astype(str)
    scores = [s for s in args.scores if s in df.columns]
    comparisons = [("S_heldout", "S_insample"), ("S_heldout", "distance"), ("S_insample", "distance"),
                   ("S_heldout", "metacell_corr"), ("S_insample", "metacell_corr")]
    tabs, difs = [], []
    for label in args.labels:
        sub = eligible(df, label)
        point = stat_table(sub, label, scores)
        boots = bootstrap(sub, label, scores, B=args.B)
        tab, dif = summarize(point, boots, comparisons)
        tabs.append(tab.assign(label=label))
        difs.append(dif.assign(label=label))
    args.out_prefix.parent.mkdir(parents=True, exist_ok=True)
    tab = pd.concat(tabs)
    dif = pd.concat(difs)
    tab.to_csv(f"{args.out_prefix}_metrics.csv", index=False)
    dif.to_csv(f"{args.out_prefix}_diffs.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_rows", 500):
        print(tab.round(3).to_string(index=False))
        print(dif.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
