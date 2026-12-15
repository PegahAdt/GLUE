"""Decoy test for the distance-prior graph.

The brief's decoy (unlinked peak, same chromosome, similar distance, weight implied by its own distance) cannot exist
here: every peak within 150 kb of a modelled gene's promoter is already linked to it. Variant: 25% of relationships are
selected and their peaks are permuted between genes within (chromosome, distance bin), never recreating an original
relationship. Each decoy takes the distance and weight of the relationship it replaces, so weight and assigned distance
carry no information about decoy status, and every gene's and peak's degree is unchanged.
"""
import json

import networkx as nx
import numpy as np
import pandas as pd

from build_graph import HERE, PG_OUT, common, folds


def main(frac=0.25, seed=0):
    rng = np.random.default_rng(seed)
    P = pd.read_csv(PG_OUT / "graph" / "pairs.csv.gz")
    orig = set(zip(P["gene"], P["peak"]))
    P["chrom"] = P["peak"].str.split(r"[:\-_]", regex=True).str[0]
    sel = np.sort(rng.choice(len(P), int(round(frac * len(P))), replace=False))
    new, n_fail = {}, 0
    taken = set(orig)  # every original pair, plus decoys already assigned: a peak can sit in several blocks via other genes
    for _, sub in P.iloc[sel].groupby(["chrom", "dist_bin"]):
        idx, G = sub.index.to_numpy(), sub["gene"].to_numpy()
        K = rng.permutation(sub["peak"].to_numpy())

        def bad():
            c = pd.Series(list(zip(G, K)))
            return np.flatnonzero(c.isin(taken).to_numpy() | c.duplicated().to_numpy())
        for _ in range(2000):
            b = bad()
            if not len(b):
                break
            i, j = rng.choice(b), rng.integers(len(K))
            K[i], K[j] = K[j], K[i]
        b = set(bad())
        if b:  # too few genes in this block: leave the whole block unmodified
            n_fail += len(idx)
            continue
        new.update(dict(zip(idx, K)))
        taken.update(zip(G, K))
    D = P[["gene", "peak", "dist", "weight", "dist_bin"]].copy()
    D["inserted"] = False
    D["replaced_peak"] = ""
    ix = np.array(sorted(new))
    D.loc[ix, "replaced_peak"] = D.loc[ix, "peak"]
    D.loc[ix, "peak"] = [new[i] for i in ix]
    D.loc[ix, "inserted"] = True
    assert not D.duplicated(["gene", "peak"]).any()
    assert not any(t in orig for t in zip(D.loc[ix, "gene"], D.loc[ix, "peak"]))
    assert (D.groupby("peak").size().sort_index() == P.groupby("peak").size().sort_index()).all()
    g = nx.read_graphml(PG_OUT / "graph" / "dist.graphml.gz")
    n0 = g.number_of_edges()
    for r in D.loc[ix].itertuples():
        g.remove_edge(r.gene, r.replaced_peak)
        g.remove_edge(r.replaced_peak, r.gene)
    for r in D.loc[ix].itertuples():
        for u, v in ((r.gene, r.peak), (r.peak, r.gene)):
            g.add_edge(u, v, dist=int(r.dist), weight=float(r.weight), type="dist", sign=1)
    assert g.number_of_edges() == n0
    D["degree"] = D.groupby("peak")["gene"].transform("size")
    D = D.sort_values(["gene", "peak"]).reset_index(drop=True)
    D["fold"] = folds.assign_folds(D, k=5, seed=seed)
    nx.write_graphml(g, PG_OUT / "graph" / "decoy.graphml.gz")
    D.to_csv(PG_OUT / "graph" / "pairs_decoy.csv.gz", index=False)
    s = {"selected": len(sel), "inserted": int(D["inserted"].sum()), "left_unmodified_infeasible_block": n_fail,
         "inserted_by_bin": D[D["inserted"]]["dist_bin"].value_counts().to_dict(),
         "strict_design": "infeasible by construction: all peaks within 150 kb are already linked",
         "graph_sha256": common.sha256_file(PG_OUT / "graph" / "decoy.graphml.gz"),
         "pairs_sha256": common.sha256_file(PG_OUT / "graph" / "pairs_decoy.csv.gz")}
    (HERE / "results" / "decoy_summary.json").write_text(json.dumps(s, indent=1) + "\n")
    print(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
