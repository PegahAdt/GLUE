"""Step 4: build a corrupted guidance graph in which 25% of relationships are replaced by distance-matched decoys.

Strict rule from the brief (decoy = modelled peak, same chromosome, TSS distance within +-25%, not linked to the
gene) is feasible for only ~10% of relationships (step0_summary.json), and for none in [0, 2 kb). Variant used here
(logged as a deviation): the decoy pool is ALL ATAC peaks on the same chromosome (incl. peaks not in the original
modelled set), same +-25% TSS-distance window, not linked to the gene in the original graph. An inserted decoy peak
that was not modelled becomes a new graph vertex (and hence a modelled feature). The replaced original relationship
is removed in both directions; its peak stays a vertex.

Selection: eligible relationships (>= 1 candidate) are visited in a seeded random order and replaced, each by a
uniformly drawn unused candidate, until 25% of all relationships are replaced.

Outputs (in $HELDOUT_OUT/step4/): corrupt.graphml.gz; committed: data/pairs_pbmc_corrupt.csv (gene, peak, dist,
dist_bin, inserted, replaced_peak, fold).
"""
import json
import sys
import pathlib

import anndata as ad
import networkx as nx
import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import common  # noqa: E402
import folds  # noqa: E402


def peak_dist(tss, ps, pe):
    return np.where(tss < ps, ps - tss, np.where(tss >= pe, tss - pe + 1, 0))


def main(frac=0.25, tol=0.25, seed=0, dry_run=False):
    I = common.inputs()["pbmc"]
    graph = nx.read_graphml(I["graph"])
    rna = ad.read_h5ad(I["rna"], backed="r")
    atac = ad.read_h5ad(I["atac"], backed="r")
    rv, av = rna.var, atac.var[["chrom", "chromStart", "chromEnd"]]
    pairs = pd.read_csv(common.HERE / "data" / "pairs_pbmc.csv")
    linked = pairs.groupby("gene")["peak"].apply(set).to_dict()
    modelled = set(pairs["peak"]) | {v for v in graph.nodes if v in av.index}
    by_chrom = {c: df for c, df in av.groupby("chrom")}
    rng = np.random.default_rng(seed)
    cands = [None] * len(pairs)
    n_modelled_only = 0
    for gene, idx in pairs.groupby("gene").indices.items():
        g = rv.loc[gene]
        tss = g["chromEnd"] - 1 if g["strand"] == "-" else g["chromStart"]
        c = by_chrom[g["chrom"]]
        d = peak_dist(tss, c["chromStart"].to_numpy(), c["chromEnd"].to_numpy())
        ok = ~c.index.isin(list(linked[gene]))
        ism = c.index.isin(list(modelled))
        for i in idx:
            di = pairs["dist"].iat[i]
            m = ok & (d >= (1 - tol) * di) & (d <= (1 + tol) * di)
            cands[i] = (c.index[m].to_numpy(), d[m])
            n_modelled_only += bool((m & ism).any())
    has = np.array([len(c[0]) > 0 for c in cands])
    n_target = int(round(frac * len(pairs)))
    elig = np.flatnonzero(has)
    order_elig = rng.permutation(elig)  # visit eligible relationships in random order until n_target are replaced
    feas = {
        "n_pairs": len(pairs), "target_replaced": n_target, "eligible": int(len(elig)),
        "frac_with_candidate_all_peaks": float(has.mean()),
        "frac_with_candidate_modelled_only": n_modelled_only / len(pairs),
        "per_bin_frac_with_candidate_all_peaks": pd.Series(has).groupby(
            pairs["dist_bin"].to_numpy()).mean().round(4).to_dict(),
    }
    print(json.dumps(feas, indent=1))
    if dry_run:
        return feas
    used = {(g, p) for g, p in pairs[["gene", "peak"]].itertuples(index=False)}
    new_rows, removed = [], []
    for i in order_elig:
        if len(removed) >= n_target:
            break
        gene, peak = pairs.at[i, "gene"], pairs.at[i, "peak"]
        names, dists = cands[i]
        order = rng.permutation(len(names))
        pick = next((j for j in order if (gene, names[j]) not in used), None)
        if pick is None:
            continue
        used.add((gene, names[pick]))
        removed.append(i)
        new_rows.append(dict(gene=gene, peak=names[pick], dist=int(dists[pick]), inserted=True, replaced_peak=peak))
    keep = pairs.drop(index=removed)[["gene", "peak", "dist"]].assign(inserted=False, replaced_peak="")
    cp = pd.concat([keep, pd.DataFrame(new_rows)], ignore_index=True).sort_values(["gene", "peak"]).reset_index(drop=True)
    cp["dist_bin"] = common.dist_bin(cp["dist"]).astype(str)
    cp["fold"] = folds.assign_folds(cp, k=5, seed=seed)
    g2 = graph.copy()
    attrs = dict(weight=1.0, sign=1, type="rev", dist=0)
    for i in removed:
        gene, peak = pairs.at[i, "gene"], pairs.at[i, "peak"]
        g2.remove_edge(gene, peak)
        g2.remove_edge(peak, gene)
    for r in new_rows:
        if r["peak"] not in g2:
            g2.add_edge(r["peak"], r["peak"], weight=1.0, sign=1, type="loop", dist=0)
        g2.add_edge(r["gene"], r["peak"], **attrs)
        g2.add_edge(r["peak"], r["gene"], **attrs)
    out = common.OUT / "step4"
    out.mkdir(parents=True, exist_ok=True)
    nx.write_graphml(g2, out / "corrupt.graphml.gz")
    cp.to_csv(common.HERE / "data" / "pairs_pbmc_corrupt.csv", index=False)
    feas.update({
        "inserted": int(cp["inserted"].sum()),
        "inserted_peaks_new_vertices": int(sum(r["peak"] not in graph for r in new_rows)),
        "corrupt_graph_vertices": g2.number_of_nodes(),
        "corrupt_graph_nonself_edges": sum(1 for a, b in g2.edges() if a != b),
        "inserted_by_bin": cp[cp["inserted"]]["dist_bin"].value_counts().to_dict(),
        "graph_sha256": common.sha256_file(out / "corrupt.graphml.gz"),
    })
    with open(common.HERE / "results" / "step4_corrupt_summary.json", "w") as f:
        json.dump(feas, f, indent=1, default=str)
    print(json.dumps(feas, indent=1, default=str))
    return feas


if __name__ == "__main__":
    main(dry_run="--dry-run" in sys.argv)
