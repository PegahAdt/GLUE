"""External-truth labels for gene-peak pairs, ported from upstream experiments/RegInf/s01_preprocessing.py.

pcHi-C (Javierre 2016, hg19 fragments lifted to hg38):
  * bait-other-end links with CHiCAGO score > 5 (strict, as upstream) in at least one of the 9 blood cell types
    Mon, nCD4, tCD4, aCD4, naCD4, nCD8, tCD8, nB, tB; plus same-fragment (bait-bait) links;
  * gene -> bait if the gene promoter (TSS expanded 2 kb upstream) is within 1 kb of the bait;
  * other end -> peak if within 1 kb;
  * positive pair = gene-bait-oe-peak path exists. Gene is "in_pchic" if it maps to at least one bait.
eQTL (GTEx v8 Whole_Blood signif_variant_gene_pairs, hg38):
  * positive pair = a significant variant for the gene overlaps the peak (window 0);
  * gene is "in_eqtl" if its Ensembl ID appears in Whole_Blood.v8.egenes.txt.gz (as upstream; that file lists all
    tested genes, significant or not).
Negatives = all other scored pairs of in_pchic / in_eqtl genes.
"""
import networkx as nx
import numpy as np
import pandas as pd
from networkx.algorithms.bipartite import biadjacency_matrix

import scglue


def _beds(rna_var, atac_var, genes, peaks):
    gv = rna_var.loc[list(genes)].assign(name=list(genes))
    pv = atac_var.loc[list(peaks)].assign(name=list(peaks))
    gbed = scglue.genomics.Bed(gv)
    pbed = scglue.genomics.Bed(pv)
    return gbed, pbed


def pchic_labels(rna_var, atac_var, genes, peaks, hic_dir, cell_types, threshold=5):
    genes, peaks = list(genes), list(peaks)
    gbed, pbed = _beds(rna_var, atac_var, genes, peaks)
    promoters = gbed.strand_specific_start_site().expand(2000, 0)
    frags = pd.read_table(f"{hic_dir}/Human_hg38/Digest_Human_HindIII.rmap", header=None,
                          names=["chrom", "chromStart", "chromEnd", "name"], dtype={"name": str})
    frags["chromStart"] -= 1
    frags.index = frags["name"]
    baits = pd.read_table(f"{hic_dir}/Human_hg38/Digest_Human_HindIII_baits_e75_ID.baitmap", header=None,
                          names=["chrom", "chromStart", "chromEnd", "name", "targets"],
                          usecols=["name"], dtype={"name": str})["name"].to_numpy()
    baits = scglue.genomics.Bed(frags.loc[baits, :])
    bait_oe = pd.read_table(f"{hic_dir}/PCHiC_peak_matrix_cutoff5.tsv",
                            usecols=["baitID", "oeID"] + list(cell_types), dtype={"baitID": str, "oeID": str})
    bait_oe = bait_oe.loc[bait_oe.loc[:, list(cell_types)].to_numpy().max(axis=1) > threshold, ["baitID", "oeID"]]
    frags_set, baits_set = set(frags["name"]), set(baits["name"])
    bait_oe = bait_oe.loc[[i in baits_set and j in frags_set for i, j in zip(bait_oe["baitID"], bait_oe["oeID"])], :]
    bait_oe = pd.concat([bait_oe, pd.DataFrame({"baitID": baits.index, "oeID": baits.index})])
    bait_oe = nx.from_pandas_edgelist(bait_oe, source="baitID", target="oeID", create_using=nx.DiGraph)
    oes = scglue.genomics.Bed(frags.loc[np.unique([e[1] for e in bait_oe.edges]), :])
    gene_bait = scglue.genomics.window_graph(promoters, baits, 1000)
    oe_peak = scglue.genomics.window_graph(oes, pbed, 1000)
    gb = biadjacency_matrix(gene_bait, genes, baits.index, weight=None)
    mat = (gb @ biadjacency_matrix(bait_oe, baits.index, oes.index, weight=None)
           @ biadjacency_matrix(oe_peak, oes.index, peaks, weight=None)).tocsr()
    in_pchic = pd.Series(np.asarray(gb.sum(axis=1)).ravel() != 0, index=genes)
    return mat, in_pchic


def eqtl_labels(rna_var, atac_var, genes, peaks, eqtl_dir):
    genes, peaks = list(genes), list(peaks)
    _, pbed = _beds(rna_var, atac_var, genes, peaks)
    gene_id_mapping = {ens: name for ens, name in zip(rna_var["gene_ids"], rna_var.index)}
    eqtl = scglue.genomics.read_bed(f"{eqtl_dir}/bed/Whole_Blood.v8.signif_variant_gene_pairs.bed.gz")
    eqtl["name"] = eqtl["name"].map(scglue.genomics.ens_trim_version).map(gene_id_mapping)
    eqtl = eqtl.df.dropna(subset=["name"])
    eqtl = scglue.genomics.Bed(eqtl.loc[eqtl["name"].isin(set(genes))])
    g = scglue.genomics.window_graph(eqtl, pbed, 0, left_sorted=True)
    edges = {(u, v) for u, v in nx.DiGraph(g).edges()}
    gi = {x: i for i, x in enumerate(genes)}
    pi = {x: i for i, x in enumerate(peaks)}
    import scipy.sparse as sp
    rows = [gi[u] for u, v in edges]
    cols = [pi[v] for u, v in edges]
    mat = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(genes), len(peaks)))
    egenes = pd.read_table(f"{eqtl_dir}/GTEx_Analysis_v8_eQTL/Whole_Blood.v8.egenes.txt.gz", usecols=["gene_id"])
    egenes = set(egenes["gene_id"].map(scglue.genomics.ens_trim_version).map(gene_id_mapping).dropna())
    in_eqtl = pd.Series([x in egenes for x in genes], index=genes)
    return mat, in_eqtl


def label_pairs(pairs, rna_var, atac_var, truth_cfg):
    """Add pchic / eqtl / in_pchic / in_eqtl columns to a (gene, peak) DataFrame."""
    genes = sorted(set(pairs["gene"]))
    peaks = sorted(set(pairs["peak"]))
    gi = {x: i for i, x in enumerate(genes)}
    pi = {x: i for i, x in enumerate(peaks)}
    r = pairs["gene"].map(gi).to_numpy()
    c = pairs["peak"].map(pi).to_numpy()
    pm, in_p = pchic_labels(rna_var, atac_var, genes, peaks, truth_cfg["hic_dir"],
                            truth_cfg["pchic_cell_types"], truth_cfg["chicago_threshold_strict_gt"])
    em, in_e = eqtl_labels(rna_var, atac_var, genes, peaks, truth_cfg["eqtl_dir"])
    out = pairs.copy()
    out["pchic"] = np.asarray(pm[r, c]).ravel() > 0
    out["eqtl"] = np.asarray(em[r, c]).ravel() > 0
    out["in_pchic"] = pairs["gene"].map(in_p).to_numpy()
    out["in_eqtl"] = pairs["gene"].map(in_e).to_numpy()
    return out
