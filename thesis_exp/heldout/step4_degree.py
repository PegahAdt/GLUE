"""Step 4 follow-up (post hoc): is original-vs-decoy separation driven by peak degree (number of genes linked to the
peak in the corrupted graph)? A previously-modelled decoy peak usually keeps its own original link, so its degree is
>= 2, whereas most original peaks have degree 1. Classes are therefore compared at matched degree.

Usage: python step4_degree.py SCORES_CORRUPT.csv OUT_PREFIX [--B 1000]
"""
import argparse
import pathlib
import sys

import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import common  # noqa: E402
import evaluate_scores as es  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("scores_csv", type=pathlib.Path)
ap.add_argument("out_prefix", type=pathlib.Path)
ap.add_argument("--B", type=int, default=1000)
a = ap.parse_args()
df = pd.read_csv(a.scores_csv)
df["dist_bin"] = common.dist_bin(df["dist"]).astype(str)
modelled = set(pd.read_csv(common.HERE / "data" / "pairs_pbmc.csv")["peak"])
df["original"] = ~df["inserted"].astype(bool)
df["degree"] = df.groupby("peak")["gene"].transform("size")
df["peak_class"] = "original"
df.loc[~df["original"], "peak_class"] = ["decoy, peak modelled before" if p in modelled else "decoy, new peak"
                                         for p in df.loc[~df["original"], "peak"]]
print(pd.crosstab(df["peak_class"], df["degree"].clip(upper=4)))
print(df.groupby(["peak_class", df["degree"].clip(upper=3)])[["S_heldout", "S_insample"]].mean().round(3))
scores = ["S_heldout", "S_insample", "distance", "metacell_corr", "random"]
old = df["peak_class"] != "decoy, new peak"
subsets = {"degree 1, all decoys": df["degree"] == 1,
           "degree >=2, all decoys": df["degree"] >= 2,
           "degree 1, decoy peak modelled before": old & (df["degree"] == 1),
           "degree 2, decoy peak modelled before": old & (df["degree"] == 2),
           "degree >=2, decoy peak modelled before": old & (df["degree"] >= 2)}
tabs, difs = [], []
for name, m in subsets.items():
    sub = df[m].reset_index(drop=True)
    tab, dif = es.summarize(es.stat_table(sub, "original", scores), es.bootstrap(sub, "original", scores, B=a.B),
                            [("S_heldout", "S_insample")])
    tabs.append(tab.assign(subset=name, n_decoy=int((~sub["original"]).sum())))
    difs.append(dif.assign(subset=name))
tab, dif = pd.concat(tabs), pd.concat(difs)
tab.to_csv(f"{a.out_prefix}_metrics.csv", index=False)
dif.to_csv(f"{a.out_prefix}_diffs.csv", index=False)
with pd.option_context("display.width", 220, "display.max_rows", 500):
    t = tab[tab["score"].isin(["S_heldout", "S_insample"])]
    print(t[["subset", "stratum", "score", "n", "pos", "auroc", "auroc_lo", "auroc_hi"]].round(3).to_string(index=False))
    print(dif[dif["metric"] == "auroc"].round(3).to_string(index=False))
