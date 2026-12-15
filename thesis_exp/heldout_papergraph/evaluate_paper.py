"""Evaluation for the distance-prior graph: external truth, prior echo, regulatory_inference, decoys.

python evaluate_paper.py main  SCORES.csv OUTDIR RUNS_ROOT [B]
python evaluate_paper.py decoy SCORES.csv OUTDIR RUNS_ROOT [B]
Distance = the graph's promoter-to-peak distance (it defines the weight and the 150 kb window). CIs: bootstrap over genes.
"""
import pathlib
import sys

import networkx as nx
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from build_graph import common
import evaluate_scores as es
import scores as sc

import scglue

BINS = ["[0,2kb)", "[2,10kb)", "[10,50kb)", "[50,150kb)"]
common.DIST_BINS = [0, 2_000, 10_000, 50_000, 150_000]  # the graph stops at 150 kb: 4 bins, so the edges must match
common.DIST_LABELS = BINS
SC = ["S_heldout", "S_insample", "distance", "metacell_corr", "random"]
CMP = [("S_heldout", "S_insample"), ("S_heldout", "distance"), ("S_insample", "distance"),
       ("S_heldout", "metacell_corr"), ("S_insample", "metacell_corr")]


def auroc_block(df, label, B, tag):
    tab, dif = es.summarize(es.stat_table(df, label, SC), es.bootstrap(df, label, SC, B=B), CMP)
    return tab.assign(**tag), dif.assign(**tag)


def per_seed(df, label, tag):
    out = []
    for s in sorted({int(c.split("seed")[1]) for c in df if c.startswith("S_heldout_seed")}):
        t = es.stat_table(df, label, [f"S_heldout_seed{s}", f"S_insample_seed{s}"])
        t["score"] = t["score"].str.replace(f"_seed{s}", "", regex=False)
        w = t.pivot_table(index="stratum", columns="score", values="auroc").reset_index()
        out.append(w.assign(seed=s, heldout_minus_insample=w["S_heldout"] - w["S_insample"], **tag))
    return pd.concat(out)


def gene_resample(df, B, seed=0):
    ix = df.reset_index(drop=True).groupby("gene").indices
    genes, rng = np.array(sorted(ix)), np.random.default_rng(seed)
    for _ in range(B):
        yield np.concatenate([ix[g] for g in rng.choice(genes, len(genes))])


def echo(df, B):
    """Spearman of each score with the edge weight: overall, within bins, and mean within-gene (genes with >= 5 pairs)."""
    df = df.reset_index(drop=True)
    R = []
    for s in ["S_insample", "S_heldout", "metacell_corr"]:
        wg = {g: spearmanr(x[s], x["weight"])[0] for g, x in df.groupby("gene") if len(x) >= 5 and x["weight"].nunique() > 1}
        wg = pd.Series(wg).dropna()
        rng = np.random.default_rng(0)
        b = [rng.choice(wg, len(wg)).mean() for _ in range(B)]
        R.append((s, "within-gene", len(wg), wg.mean(), *np.quantile(b, [.025, .975])))
        for st in ["overall"] + BINS:
            x = df if st == "overall" else df[df["dist_bin"] == st]
            x = x.reset_index(drop=True)
            a, w = x[s].to_numpy(), x["weight"].to_numpy()
            b = [spearmanr(a[i], w[i])[0] for i in gene_resample(x, min(B, 300))]
            R.append((s, st, len(x), spearmanr(a, w)[0], *np.quantile(b, [.025, .975])))
    return pd.DataFrame(R, columns=["score", "stratum", "n", "spearman_with_weight", "lo", "hi"])


def reg_inf(df, runs, seeds):
    locs = [sc.load_loc(runs / f"pg_full_seed{s}") for s in seeds]
    feats = locs[0].index
    skel = nx.from_pandas_edgelist(df, "gene", "peak", create_using=nx.DiGraph)
    g = scglue.genomics.regulatory_inference(feats, [x.loc[feats].to_numpy() for x in locs], skel,
                                             alternative="greater", random_state=0)
    e = nx.to_pandas_edgelist(g).rename(columns={"source": "gene", "target": "peak", "score": "ri_score"})
    m = df.merge(e[["gene", "peak", "ri_score", "pval", "qval"]], on=["gene", "peak"], validate="one_to_one")
    assert len(m) == len(df) and np.allclose(m["ri_score"], m["S_insample"], atol=1e-4)
    return m


def sig_table(df, label, B, tag):
    """Positive rate among significant (q < 0.05) vs non-significant pairs, per bin; CI of the difference over genes."""
    R = []
    for st in ["overall"] + BINS:
        x = (df if st == "overall" else df[df["dist_bin"] == st]).reset_index(drop=True)
        if not len(x):
            continue
        y, q = x[label].to_numpy(float), x["qval"].to_numpy() < 0.05

        def rates(i):
            a, b = y[i][q[i]], y[i][~q[i]]
            return (a.mean() if len(a) else np.nan, b.mean() if len(b) else np.nan)
        s, n = rates(np.arange(len(x)))
        d = np.array([np.subtract(*rates(i)) for i in gene_resample(x, B)])
        lo, hi = np.nanquantile(d, [.025, .975]) if np.isfinite(d).any() else (np.nan, np.nan)
        R.append(dict(stratum=st, n_sig=int(q.sum()), n_nonsig=int((~q).sum()), frac_sig=q.mean(), pos_rate_sig=s,
                      pos_rate_nonsig=n, diff=s - n, lo=lo, hi=hi, median_dist_sig=float(x.loc[q, "dist"].median()),
                      median_dist_nonsig=float(x.loc[~q, "dist"].median()), **tag))
    return pd.DataFrame(R)


def main():
    mode, csv, out, runs = sys.argv[1], sys.argv[2], pathlib.Path(sys.argv[3]), pathlib.Path(sys.argv[4])
    B = int(sys.argv[5]) if len(sys.argv) > 5 else 1000
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(csv)
    df["dist_bin"] = common.dist_bin(df["dist"].clip(upper=149_999)).astype(str)
    seeds = sorted({int(c.split("seed")[1]) for c in df if c.startswith("S_heldout_seed")})
    save = lambda t, n: (t.to_csv(out / f"{n}.csv", index=False), print(f"\n== {n}\n", t.round(3).to_string(index=False)))  # noqa: E731
    if mode == "decoy":
        df["original"] = ~df["inserted"].astype(bool)
        T, D, S = [], [], []
        for name, m in {"all": df["degree"] > 0, "degree 1": df["degree"] == 1, "degree >=2": df["degree"] >= 2}.items():
            x = df[m].reset_index(drop=True)
            t, d = auroc_block(x, "original", B, {"subset": name})
            T.append(t), D.append(d), S.append(per_seed(x, "original", {"subset": name}))
        save(pd.concat(T), "decoy_metrics"), save(pd.concat(D), "decoy_diffs"), save(pd.concat(S), "decoy_per_seed")
        return
    save(echo(df, B), "prior_echo")
    df = reg_inf(df, runs, seeds)
    df.to_csv(out / "scores_with_pval.csv.gz", index=False)
    cov = df["in_pchic"].astype(bool) & df["in_eqtl"].astype(bool)
    T, D, S, Q = [], [], [], []
    for sub, m in {"primary": cov | True, "paper-like genes": cov}.items():
        for lab in ("pchic", "eqtl"):
            x = es.eligible(df[m], lab)
            tag = {"gene_set": sub, "label": lab}
            t, d = auroc_block(x, lab, B, tag)
            T.append(t), D.append(d), S.append(per_seed(x, lab, tag)), Q.append(sig_table(x, lab, B, tag))
    save(pd.concat(T), "metrics"), save(pd.concat(D), "diffs"), save(pd.concat(S), "per_seed"), save(pd.concat(Q), "regulatory_inference")


if __name__ == "__main__":
    main()
