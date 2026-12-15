"""Step 4: how well do S_heldout and S_insample separate original relationships (positive) from inserted
distance-matched decoys (negative) in the corrupted graph? Overall, within TSS-distance bins, within gene; 95% CIs
from bootstrap over genes. Also on a confound-reduced subset that keeps only decoys whose peak was already modelled
in the original graph (so 'peak is new' cannot separate the classes).

Usage: python step4_evaluate.py SCORES_CORRUPT.csv OUT_PREFIX [--B 1000]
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
orig_peaks = set(pd.read_csv(common.HERE / "data" / "pairs_pbmc.csv")["peak"])
df["original"] = ~df["inserted"].astype(bool)
df["decoy_peak_new"] = df["inserted"].astype(bool) & ~df["peak"].isin(orig_peaks)
scores = [s for s in ["S_heldout", "S_insample", "distance", "metacell_corr", "random"] if s in df]
comparisons = [("S_heldout", "S_insample"), ("S_heldout", "metacell_corr"), ("S_insample", "metacell_corr")]
seeds = sorted(int(c[len("S_heldout_seed"):]) for c in df.columns if c.startswith("S_heldout_seed"))
tabs, difs, per_seed = [], [], []
for subset, sub in [("all", df), ("decoy_peak_previously_modelled", df[~df["decoy_peak_new"]])]:
    sub = sub.reset_index(drop=True)
    point = es.stat_table(sub, "original", scores)
    boots = es.bootstrap(sub, "original", scores, B=a.B)
    tab, dif = es.summarize(point, boots, comparisons)
    tabs.append(tab.assign(subset=subset))
    difs.append(dif.assign(subset=subset))
    for s in seeds:
        t = es.stat_table(sub, "original", [f"S_heldout_seed{s}", f"S_insample_seed{s}"])
        t["score"] = t["score"].str.replace(f"_seed{s}", "", regex=False)
        w = t.pivot_table(index="stratum", columns="score", values="auroc").reset_index()
        w["heldout_minus_insample"] = w["S_heldout"] - w["S_insample"]
        per_seed.append(w.assign(seed=s, subset=subset))
tab, dif = pd.concat(tabs), pd.concat(difs)
pd.concat(per_seed).to_csv(f"{a.out_prefix}_per_seed.csv", index=False)
tab.to_csv(f"{a.out_prefix}_metrics.csv", index=False)
dif.to_csv(f"{a.out_prefix}_diffs.csv", index=False)
with pd.option_context("display.width", 200, "display.max_rows", 500):
    print(tab.round(3).to_string(index=False))
    print(dif.round(3).to_string(index=False))
