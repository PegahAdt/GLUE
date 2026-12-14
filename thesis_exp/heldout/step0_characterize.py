"""Step 0: characterize the PBMC guidance graph, external truth coverage, fold design and decoy feasibility.

Writes (small, committed):
  thesis_exp/heldout/data/pairs_pbmc.csv   one row per unique gene-peak relationship with distance, bin, labels, fold
  thesis_exp/heldout/results/step0_summary.json
"""
import json
import sys

import anndata as ad
import networkx as nx
import numpy as np
import pandas as pd

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import common  # noqa: E402
import folds  # noqa: E402
import labels  # noqa: E402


def decoy_candidates(pairs, rna_var, atac_var, modelled_peaks, tol=0.25):
    """Number of modelled peaks on the same chromosome at TSS distance within +-tol of each pair's distance,
    not linked to that gene in the graph."""
    linked = pairs.groupby("gene")["peak"].apply(set).to_dict()
    pv = atac_var.loc[list(modelled_peaks), ["chrom", "chromStart", "chromEnd"]]
    by_chrom = {c: df for c, df in pv.groupby("chrom")}
    counts = np.zeros(len(pairs), dtype=int)
    for gene, idx in pairs.groupby("gene").indices.items():
        gr = rna_var.loc[gene]
        tss = gr["chromEnd"] - 1 if gr["strand"] == "-" else gr["chromStart"]
        cand = by_chrom.get(gr["chrom"])
        if cand is None:
            continue
        ps, pe = cand["chromStart"].to_numpy(), cand["chromEnd"].to_numpy()
        d = np.where(tss < ps, ps - tss, np.where(tss >= pe, tss - pe + 1, 0))
        notlinked = ~cand.index.isin(list(linked[gene]))
        for i in idx:
            di = pairs["dist"].iat[i]
            lo, hi = (1 - tol) * di, (1 + tol) * di
            counts[i] = int(((d >= lo) & (d <= hi) & notlinked).sum())
    return counts


def main():
    cfg = common.inputs()
    I = cfg["pbmc"]
    graph = nx.read_graphml(I["graph"])
    rna = ad.read_h5ad(I["rna"], backed="r")
    atac = ad.read_h5ad(I["atac"], backed="r")
    rna_var, atac_var = rna.var.copy(), atac.var.copy()
    genes = [v for v in graph.nodes if v in rna_var.index]
    peaks = [v for v in graph.nodes if v in atac_var.index]
    pairs = common.read_pairs(graph, genes)
    pairs["dist"] = common.tss_distance(pairs, rna_var, atac_var)
    pairs["dist_bin"] = common.dist_bin(pairs["dist"])
    # Overlap type: promoter (TSS-2kb..TSS) vs gene body only
    pairs = labels.label_pairs(pairs, rna_var, atac_var, cfg["truth"])
    pairs["fold"] = folds.assign_folds(pairs, k=5, seed=0)
    pairs["n_decoy_candidates"] = decoy_candidates(pairs, rna_var, atac_var, peaks)

    S = {}
    S["graph"] = {
        "path": I["graph"], "sha256": common.sha256_file(I["graph"]),
        "vertices": graph.number_of_nodes(), "genes": len(genes), "peaks": len(peaks),
        "self_loops": sum(1 for u, v in graph.edges() if u == v),
        "directed_nonself_edges": sum(1 for u, v in graph.edges() if u != v),
        "unique_pairs": len(pairs),
        "edge_weights": sorted({round(d["weight"], 6) for _, _, d in graph.edges(data=True)}),
        "edge_signs": sorted({d["sign"] for _, _, d in graph.edges(data=True)}),
        "rule": I["graph_rule"],
        "hvf": "genes = 2000 RNA HVGs (rna.var.highly_variable); peaks = all ATAC peaks linked to an HVG "
               "(propagate_highly_variable), i.e. a subset of 107194 peaks",
    }
    rpg = pairs.groupby("gene").size().reindex(genes, fill_value=0)
    S["relationships_per_gene"] = {
        "genes_with_0": int((rpg == 0).sum()), "mean": float(rpg.mean()),
        "quantiles": {str(q): float(rpg.quantile(q)) for q in [0, .1, .25, .5, .75, .9, .99, 1]},
    }
    ppg = pairs.groupby("peak").size()
    S["genes_per_peak"] = {str(k): int(v) for k, v in ppg.value_counts().sort_index().items()}
    S["tss_distance_bp"] = {
        "quantiles": {str(q): float(pairs["dist"].quantile(q)) for q in [0, .1, .25, .5, .75, .9, .99, 1]},
        "bin_counts": {str(k): int(v) for k, v in pairs["dist_bin"].value_counts(sort=False).items()},
    }
    lab = {}
    for name, flag in [("pchic", "in_pchic"), ("eqtl", "in_eqtl")]:
        sub = pairs[pairs[flag]]
        if name == "pchic":
            sub_eval = sub[sub["dist"] >= 10_000]
        else:
            sub_eval = sub
        per_bin = sub_eval.groupby("dist_bin", observed=False)[name].agg(["size", "sum", "mean"])
        within = sub_eval.groupby("gene")[name].agg(["sum", "size"])
        lab[name] = {
            "genes_eligible": int(pairs.loc[pairs[flag], "gene"].nunique()),
            "pairs_eligible": int(len(sub)), "positives_eligible": int(sub[name].sum()),
            "pairs_evaluated": int(len(sub_eval)), "positives_evaluated": int(sub_eval[name].sum()),
            "per_bin": {str(k): {"n": int(r["size"]), "pos": int(r["sum"]),
                                 "pos_rate": (None if r["size"] == 0 else float(r["mean"]))}
                        for k, r in per_bin.iterrows()},
            "genes_with_pos_and_neg": int(((within["sum"] > 0) & (within["sum"] < within["size"])).sum()),
        }
    S["labels"] = lab
    fb = pd.crosstab(pairs["fold"], pairs["dist_bin"])
    iso = {}
    for f in range(5):
        keep = pairs[pairs["fold"] != f]
        iso[f] = {"isolated_genes": int(len(set(genes) - set(keep["gene"]))),
                  "isolated_peaks": int(len(set(peaks) - set(keep["peak"])))}
    S["folds"] = {"sizes": {str(k): int(v) for k, v in pairs["fold"].value_counts().sort_index().items()},
                  "by_bin": {str(f): {str(b): int(fb.loc[f, b]) for b in fb.columns} for f in fb.index},
                  "isolated_after_removal": iso,
                  "genes_spread": folds.spread_report(pairs)}
    feas = pairs.groupby("dist_bin", observed=False)["n_decoy_candidates"].agg(
        n="size", frac_with_decoy=lambda x: float((x > 0).mean()), median="median")
    S["decoy_feasibility"] = {
        "rule": "modelled peak, same chromosome, TSS distance within +-25%, not linked to the gene",
        "overall_frac_with_decoy": float((pairs["n_decoy_candidates"] > 0).mean()),
        "per_bin": {str(k): {"n": int(r["n"]), "frac_with_decoy": float(r["frac_with_decoy"]),
                             "median_candidates": float(r["median"])} for k, r in feas.iterrows()},
    }
    outd = common.HERE / "data"
    outd.mkdir(exist_ok=True)
    pairs.to_csv(outd / "pairs_pbmc.csv", index=False)
    S["pairs_csv_sha256"] = common.sha256_file(outd / "pairs_pbmc.csv")
    resd = common.HERE / "results"
    resd.mkdir(exist_ok=True)
    with open(resd / "step0_summary.json", "w") as f:
        json.dump(S, f, indent=1, default=str)
    print(json.dumps(S, indent=1, default=str))


if __name__ == "__main__":
    main()
