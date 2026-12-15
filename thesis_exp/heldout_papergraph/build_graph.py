"""Side analysis: replication of the GLUE paper's regulatory case study (non-canonical graph by design).

Distance-prior graph: promoter (TSS + 2 kb upstream) to every peak within 150 kb, weight = dist_power_decay(distance).
No pcHi-C / eQTL layers. Genes = the canonical 2,000 PBMC HVGs. Also writes the gene-peak pair table with folds and
external-truth labels (labels are used only in evaluation).

Outputs in $PG_OUT/graph: dist.graphml.gz, pairs.csv.gz; committed: results/graph_summary.json
"""
import json
import os
import pathlib
import sys

import anndata as ad
import networkx as nx
import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "heldout"))
import common  # noqa: E402
import folds  # noqa: E402
import labels  # noqa: E402

import scglue  # noqa: E402

PG_OUT = pathlib.Path(os.environ.get("PG_OUT", "/scratch/paa40/glue_thesis_exp/heldout_papergraph"))


def main():
    cfg = common.inputs()
    rna = ad.read_h5ad(cfg["pbmc"]["rna"], backed="r")
    atac = ad.read_h5ad(cfg["pbmc"]["atac"], backed="r")
    hvg = list(rna.var_names[rna.var["highly_variable"]])
    genes = scglue.genomics.Bed(rna.var.assign(name=rna.var_names))
    peaks = scglue.genomics.Bed(atac.var.assign(name=atac.var_names))
    promoters = genes.strand_specific_start_site().expand(2000, 0)
    g = nx.DiGraph(scglue.genomics.window_graph(
        promoters, peaks, 150000,
        attr_fn=lambda l, r, d: {"dist": abs(d), "weight": scglue.genomics.dist_power_decay(abs(d)), "type": "dist"}))
    reach = scglue.graph.reachable_vertices(g, hvg)
    n_all = g.number_of_edges()
    g = scglue.graph.compose_multigraph(g, g.reverse())
    for v in reach:
        g.add_edge(v, v, dist=0, weight=1.0, type="loop")
    nx.set_edge_attributes(g, 1, "sign")
    multi = g.subgraph(sorted(reach)).copy()
    # peaks reachable from modelled genes may also link to genes that are not modelled; those genes are not in `reach`
    sub = nx.DiGraph(multi)
    assert sub.number_of_edges() == multi.number_of_edges()  # no parallel edges, so DiGraph is lossless
    out = PG_OUT / "graph"
    nx.write_graphml(sub, out / "dist.graphml.gz")

    hs = set(hvg)
    rows = [(u, v, d["dist"], d["weight"]) for u, v, d in sub.edges(data=True) if u != v and u in hs]
    pairs = pd.DataFrame(rows, columns=["gene", "peak", "dist", "weight"]).sort_values(["gene", "peak"]).reset_index(drop=True)
    pairs["dist"] = pairs["dist"].astype(int)
    pairs["tss_dist"] = common.tss_distance(pairs, rna.var, atac.var)
    pairs["dist_bin"] = common.dist_bin(pairs["dist"].clip(upper=149_999)).astype(str)  # last bin closed at 150 kb
    pairs["fold"] = folds.assign_folds(pairs, k=5, seed=0)
    pairs = labels.label_pairs(pairs, rna.var, atac.var, cfg["truth"])
    pairs.to_csv(out / "pairs.csv.gz", index=False)

    per_gene = pairs.groupby("gene").size().reindex(hvg, fill_value=0)
    deg = pairs.groupby("peak").size()
    w = pairs["weight"]
    s = {
        "label": "side analysis: replication of the GLUE paper's regulatory case study (non-canonical graph by design)",
        "recipe": "window_graph(promoter = TSS + 2 kb upstream, peaks, 150000), weight = dist_power_decay(|d|), reverse edges, self-loops weight 1, sign 1; no pcHi-C/eQTL edges",
        "graph_sha256": common.sha256_file(out / "dist.graphml.gz"), "pairs_sha256": common.sha256_file(out / "pairs.csv.gz"),
        "pairs_all_genes_before_restriction": n_all,
        "vertices": sub.number_of_nodes(), "modelled_genes": len(hvg), "modelled_peaks": len(reach) - len(hvg),
        "canonical_modelled_peaks": 13205, "genes_without_edges": int((per_gene == 0).sum()),
        "unique_pairs": len(pairs), "directed_nonself_edges": sum(u != v for u, v in sub.edges()),
        "self_loops": nx.number_of_selfloops(sub),
        "edges_per_gene_min_q1_median_q3_max": per_gene.quantile([0, .25, .5, .75, 1]).tolist(),
        "genes_per_peak_min_median_max": [int(deg.min()), float(deg.median()), int(deg.max())],
        "frac_peaks_single_gene": float((deg == 1).mean()),
        "weight_min_q1_median_q3_max": w.quantile([0, .25, .5, .75, 1]).tolist(),
        "weight_formula_max_abs_error_vs_(d_kb+1)^-0.75": float((w - (pairs["dist"] / 1000 + 1) ** -0.75).abs().max()),
        "signs": sorted({d["sign"] for _, _, d in sub.edges(data=True)}),
        "dist_max": int(pairs["dist"].max()), "pairs_per_bin": pairs["dist_bin"].value_counts().to_dict(),
        "fold_sizes": pairs["fold"].value_counts().sort_index().tolist(),
        "spearman_fold_spread": folds.spread_report(pairs),
        "genes_in_pchic": int(pairs.groupby("gene")["in_pchic"].first().sum()),
        "genes_in_eqtl": int(pairs.groupby("gene")["in_eqtl"].first().sum()),
        "pos_rate_by_bin": {lab: pairs[pairs[f"in_{lab}"]].groupby("dist_bin")[lab].mean().round(4).to_dict() for lab in ("pchic", "eqtl")},
    }
    s["fold_spread"] = s.pop("spearman_fold_spread")
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "graph_summary.json").write_text(json.dumps(s, indent=1, default=float) + "\n")
    print(json.dumps(s, indent=1, default=float))


if __name__ == "__main__":
    main()
