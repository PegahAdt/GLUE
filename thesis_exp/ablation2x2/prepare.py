#!/usr/bin/env python
r"""
Prepare inputs for the ablation2x2 experiment (one dataset per call).

Produces, in ``<outdir>/inputs/<dataset>/``:

* ``rna.h5ad`` / ``atac.h5ad``: train + validation cells only (test cells are
  dropped here and never touched again), raw counts in ``X`` restricted to the
  modelled features (RNA HVGs / graph-linked peaks), ``obsm["X_pca"]`` /
  ``obsm["X_lsi"]`` fitted on **training cells only** and projected onto
  validation cells. ``obs`` carries ``cell_id``, ``partition``, the label and
  ``s2_half`` (A/B for training cells, setting S2).
* ``graph_original.graphml.gz`` (verbatim copy) and
  ``graph_rewired_seed<k>.graphml.gz`` (degree-preserving double-edge swaps).
* ``probe_edges.csv``: fixed sample of positive (original-graph) and negative
  gene-peak pairs for the graph-NLL diagnostic.
* ``prepare_receipt.json``

and, in the repository, ``thesis_exp/ablation2x2/split_<dataset>.csv`` and
``s2_halves_<dataset>.csv`` (small, committed).

Preprocessing mirrors ``evaluation/workflow/scripts/run_GLUE.py`` (normalize_total
-> HVG -> log1p -> scale(max 10) -> PCA 100; TF-IDF/log1p(1e4)/randomized SVD
LSI 100 over all peaks, n_iter=15, row standardization), except that every
statistic (target sum, scaling moments, PCA basis, IDF, SVD basis) is fitted
on training cells only.
"""
import argparse
import datetime
import hashlib
import json
import pathlib
import shutil
import socket

import anndata as ad
import networkx as nx
import numpy as np
import pandas as pd
import scipy.sparse as sp
import sklearn.utils.extmath
from sklearn.decomposition import PCA
from sklearn.preprocessing import normalize

HERE = pathlib.Path(__file__).resolve().parent

DATASETS = {
    "shareseq": dict(
        rna="/project/6001426/paa40/GlUE_Exp/GLUE/evaluation/shareseq_ma2020/data/rna_prepared.h5ad",
        atac="/project/6001426/paa40/GlUE_Exp/GLUE/evaluation/shareseq_ma2020/data/atac_prepared.h5ad",
        graph="/project/6001426/paa40/GlUE_Exp/GLUE/evaluation/shareseq_ma2020/data/guidance.graphml.gz",
        split="/scratch/paa40/gated_frozen_gate_training/inputs/shareseq_heldout/evaluation_only/cells.csv.gz",
        split_sha256="6387be1f82119132797b6c2b3a7cae7397e4c052c5f4b73e5a5a74f1ae875a8e",
        label="cell_type",
        expect=dict(cells=32231, hvg=2000, peaks=45464, vertices=47464, pairs=45650,
                    nonself=91300, loops=47464,
                    split={"train": 26107, "validation": 2901, "test": 3223}),
    ),
    "pbmc": dict(
        # Canonical thesis files (canonical-configuration note, section 1)
        rna="/project/6001426/paa40/GLUE/GLUE/data/dataset/10x-Multiome-Pbmc10k-RNA-glue-ready.h5ad",
        atac="/project/6001426/paa40/GLUE/GLUE/data/dataset/10x-Multiome-Pbmc10k-ATAC-glue-ready.h5ad",
        graph="/project/6001426/paa40/GLUE/GLUE/data/dataset/10x-Multiome-Pbmc10k-guidance.graphml.gz",
        # The canonical file is the full prior (136,289 vertices). The modelled graph is its subgraph
        # induced on the 2,000 HVGs + their linked peaks (no rebuilding); it must equal the thesis
        # pipeline's sub.graphml.gz edge-for-edge.
        restrict_to_hvg=True,
        reference_subgraph="/project/6001426/paa40/GlUE_Exp/GLUE/evaluation/results_gcn_h100/raw/"
                           "10x-Multiome-Pbmc10k/original/gene_region:combined-extend_range:0-corrupt_rate:0.0-"
                           "corrupt_seed:0/sub.graphml.gz",
        # Same cells/counts as the thesis config.yaml inputs; verified equal in prepare
        counts_reference=dict(
            rna="/project/6001426/paa40/GlUE_Exp/GLUE/data/dataset/10x-Multiome-Pbmc10k-RNA.h5ad",
            atac="/project/6001426/paa40/GlUE_Exp/GLUE/data/dataset/10x-Multiome-Pbmc10k-ATAC.h5ad"),
        split=None,
        label="cell_type",
        expect=dict(cells=9631, hvg=2000, peaks=13205, vertices=15205, pairs=13493,
                    nonself=26986, loops=15205, split=None),
    ),
}


def sha256(path, chunk=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def check(cond, msg):
    if not cond:
        raise RuntimeError(msg)


# ----------------------------------------------------------------------------- split
def deterministic_split(cell_ids, n_train=None, n_val=None):
    r"""Brief procedure: sort suffix-free IDs as strings, default_rng(0).permutation."""
    ids = np.array(sorted(str(c) for c in cell_ids))
    perm = np.random.default_rng(0).permutation(ids.size)
    n = ids.size
    n_train = int(np.floor(0.81 * n)) if n_train is None else n_train
    n_val = int(np.floor(0.09 * n)) if n_val is None else n_val
    part = np.empty(n, dtype=object)
    part[perm[:n_train]] = "train"
    part[perm[n_train:n_train + n_val]] = "validation"
    part[perm[n_train + n_val:]] = "test"
    return pd.DataFrame({"cell_id": ids, "partition": part})


def membership_sha(df):
    return hashlib.sha256(
        "\n".join(f"{c}\t{p}" for c, p in zip(df.cell_id, df.partition)).encode()
    ).hexdigest()


# ----------------------------------------------------------------------------- graph
def graph_stats(g):
    loops = sum(1 for u, v in g.edges() if u == v)
    pairs = {frozenset((u, v)) for u, v in g.edges() if u != v}
    return dict(vertices=g.number_of_nodes(), loops=loops,
                nonself=g.number_of_edges() - loops, pairs=len(pairs))


def gene_peak_pairs(g, genes):
    r"""Unique (gene, peak, attrs) relationships from a symmetric guidance graph."""
    out = {}
    for u, v, d in g.edges(data=True):
        if u == v:
            continue
        gene, peak = (u, v) if u in genes else (v, u)
        check(gene in genes and peak not in genes, f"Non gene-peak edge {u}-{v}")
        key = (gene, peak)
        attrs = (float(d["weight"]), int(d["sign"]))
        check(out.get(key, attrs) == attrs, f"Asymmetric attributes on {key}")
        out[key] = attrs
    return out


def rewire(pairs, seed, swaps_per_edge=10, max_survival=0.01):
    r"""
    Degree-preserving double-edge swaps on the bipartite gene-peak relation.

    (g1, p1), (g2, p2) -> (g1, p2), (g2, p1), rejected if either new pair
    already exists or g1 == g2 or p1 == p2. Each new pair inherits the
    (weight, sign) of the pair it replaces at the same **gene** end, so the
    weight/sign multiset is preserved exactly.
    """
    rng = np.random.default_rng(seed)
    edges = [[g, p, a] for (g, p), a in pairs.items()]
    present = {(g, p) for g, p, _ in edges}
    original = set(present)
    m = len(edges)
    attempts = accepted = 0
    target = swaps_per_edge * m
    while True:
        i, j = rng.integers(0, m, size=2)
        attempts += 1
        g1, p1, a1 = edges[i]
        g2, p2, a2 = edges[j]
        if i == j or g1 == g2 or p1 == p2 or (g1, p2) in present or (g2, p1) in present:
            continue
        present.difference_update({(g1, p1), (g2, p2)})
        present.update({(g1, p2), (g2, p1)})
        edges[i] = [g1, p2, a1]
        edges[j] = [g2, p1, a2]
        accepted += 1
        if accepted >= target and accepted % m == 0:
            if len(original & present) / m < max_survival:
                break
        check(attempts < 1000 * m, "Rewiring did not reach the survival target")
    new = {(g, p): a for g, p, a in edges}
    check(len(new) == m, "Duplicate pairs after rewiring")
    survival = len(original & set(new)) / m
    return new, dict(attempts=int(attempts), accepted=int(accepted),
                     swaps_per_edge=accepted / m, survival_fraction=survival,
                     surviving_pairs=len(original & set(new)))


def build_graph(vertices, pairs):
    g = nx.DiGraph()
    for v in vertices:
        g.add_edge(v, v, weight=1.0, sign=1, type="loop")
    for (gene, peak), (w, s) in pairs.items():
        g.add_edge(gene, peak, weight=w, sign=s, type="fwd")
        g.add_edge(peak, gene, weight=w, sign=s, type="rev")
    return g


def degree_signature(pairs):
    gd, pd_ = {}, {}
    for g, p in pairs:
        gd[g] = gd.get(g, 0) + 1
        pd_[p] = pd_.get(p, 0) + 1
    return gd, pd_


# ----------------------------------------------------------------------------- features
def rna_pca(rna, train_mask, n_comps=100):
    X = rna.X.tocsr().astype(np.float64) if sp.issparse(rna.X) else sp.csr_matrix(rna.X, dtype=np.float64)
    totals = np.asarray(X.sum(axis=1)).ravel()
    target = float(np.median(totals[train_mask]))  # sc.pp.normalize_total default, train cells
    Xn = sp.diags(target / np.maximum(totals, 1e-12)) @ X
    hvg = rna.var["highly_variable"].to_numpy()
    Xn = np.log1p(Xn[:, hvg].toarray())
    mu = Xn[train_mask].mean(axis=0)
    sd = Xn[train_mask].std(axis=0, ddof=1)  # sc.pp.scale uses unbiased std
    sd[sd == 0] = 1.0
    Xs = np.clip((Xn - mu) / sd, -10, 10)  # sc.pp.scale(max_value=10, zero_center=True)
    pca = PCA(n_components=n_comps, svd_solver="arpack", random_state=0).fit(Xs[train_mask])
    return pca.transform(Xs).astype(np.float32), dict(
        target_sum=target, explained_variance_ratio_sum=float(pca.explained_variance_ratio_.sum()))


def atac_lsi(atac, train_mask, n_comps=100, n_iter=15):
    X = atac.X.tocsr().astype(np.float64)
    colsum_train = np.asarray(X[train_mask].sum(axis=0)).ravel()
    keep = colsum_train > 0
    X = X[:, keep]
    idf = train_mask.sum() / colsum_train[keep]
    tf = sp.diags(1 / np.maximum(np.asarray(X.sum(axis=1)).ravel(), 1e-12)) @ X
    Xt = tf @ sp.diags(idf)
    Xt = normalize(Xt, norm="l1")
    Xt.data = np.log1p(Xt.data * 1e4)
    U, S, VT = sklearn.utils.extmath.randomized_svd(
        Xt[train_mask], n_comps, n_iter=n_iter, random_state=0)
    Z = (Xt @ VT.T) / S  # equals U on training cells
    Z -= Z.mean(axis=1, keepdims=True)
    Z /= Z.std(axis=1, ddof=1, keepdims=True)
    return np.asarray(Z, dtype=np.float32), dict(peaks_used_for_lsi=int(keep.sum()),
                                                 peaks_dropped_zero_in_train=int((~keep).sum()))


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=sorted(DATASETS))
    ap.add_argument("--outdir", type=pathlib.Path,
                    default=pathlib.Path("/scratch/paa40/glue_thesis_exp/ablation2x2/outputs"))
    ap.add_argument("--graph-seed", type=int, default=0)
    ap.add_argument("--n-probe-pos", type=int, default=2000)
    ap.add_argument("--probe-neg-ratio", type=int, default=10)
    args = ap.parse_args()
    start = datetime.datetime.now().isoformat(timespec="seconds")
    cfg = DATASETS[args.dataset]
    exp = cfg["expect"]
    out = args.outdir / "inputs" / args.dataset
    out.mkdir(parents=True, exist_ok=True)
    receipt = dict(dataset=args.dataset, start=start, host=socket.gethostname(),
                   sources={k: dict(path=cfg[k], sha256=sha256(cfg[k]))
                            for k in ("rna", "atac", "graph")})

    print("[1] reading", flush=True)
    rna = ad.read_h5ad(cfg["rna"])
    atac = ad.read_h5ad(cfg["atac"])
    graph = nx.read_graphml(cfg["graph"])
    receipt["canonical_graph"] = dict(path=cfg["graph"], sha256=receipt["sources"]["graph"]["sha256"],
                                      **graph_stats(graph))
    if cfg.get("restrict_to_hvg"):
        hvg = set(rna.var_names[rna.var["highly_variable"]])
        rna_names = set(rna.var_names)
        linked = {v for g_ in hvg for v in graph.successors(g_) if v not in rna_names}
        graph = graph.subgraph(hvg | linked).copy()
        ref = nx.read_graphml(cfg["reference_subgraph"])
        check(set(graph.edges()) == set(ref.edges()) and set(graph.nodes) == set(ref.nodes),
              "HVG-restricted canonical graph differs from the thesis sub.graphml.gz")
        receipt["derived_graph"] = dict(rule="subgraph induced on HVG genes + peaks linked to them",
                                        equals_reference=dict(path=cfg["reference_subgraph"],
                                                              sha256=sha256(cfg["reference_subgraph"])))
    for mod, a in (("rna", rna), ("atac", atac)):
        # glue-ready files: X may be scaled (PBMC RNA); raw counts are in layers["counts"]
        if "counts" in a.layers:
            a.X = sp.csr_matrix(a.layers["counts"])
            del a.layers["counts"]
            receipt.setdefault("counts_source", {})[mod] = 'layers["counts"]'
        else:
            receipt.setdefault("counts_source", {})[mod] = "X"
        xd = a.X.data if sp.issparse(a.X) else np.asarray(a.X)
        check(xd.min() >= 0 and np.array_equal(xd, np.round(xd)), f"{mod}: counts are not raw integers")
        if cfg.get("counts_reference"):
            r = ad.read_h5ad(cfg["counts_reference"][mod])
            check((r.obs_names == a.obs_names).all() and (r.var_names == a.var_names).all(),
                  f"{mod}: glue-ready names differ from reference")
            d = (sp.csr_matrix(r.X) != sp.csr_matrix(a.X)).nnz
            check(d == 0, f"{mod}: glue-ready counts differ from raw counts reference ({d} entries)")
            receipt.setdefault("counts_reference_identical", {})[mod] = cfg["counts_reference"][mod]
            del r
    check(rna.n_obs == atac.n_obs == exp["cells"], "Cell count differs from thesis")
    check((rna.obs_names == atac.obs_names).all(), "RNA/ATAC cell order differs")
    check(int(rna.var["highly_variable"].sum()) == exp["hvg"], "HVG count differs")
    gs = graph_stats(graph)
    check(all(gs[k] == exp[k] for k in ("vertices", "pairs", "nonself", "loops")),
          f"Graph stats differ: {gs}")
    genes = set(rna.var_names[rna.var["highly_variable"]])
    check(genes <= set(graph.nodes), "HVGs missing from graph")
    peaks_in_graph = [p for p in atac.var_names if graph.has_node(p)]
    check(len(peaks_in_graph) == exp["peaks"], f"Graph peaks {len(peaks_in_graph)} != {exp['peaks']}")
    check(len(genes) + len(peaks_in_graph) == gs["vertices"], "Graph has vertices outside data")
    receipt["verified"] = dict(graph=gs, cells=int(rna.n_obs), hvg=len(genes), peaks=len(peaks_in_graph))

    print("[2] split", flush=True)
    if cfg["split"]:
        sp_df = pd.read_csv(cfg["split"], usecols=["cell_id", "partition"], dtype=str)
        check(membership_sha(sp_df) == cfg["split_sha256"], "Thesis split digest differs")
        split_src = dict(kind="thesis", path=cfg["split"], sha256=sha256(cfg["split"]))
    else:
        sp_df = deterministic_split(rna.obs_names)
        split_src = dict(kind="deterministic_brief_procedure", rng="numpy.default_rng(0).permutation",
                         order="sorted obs_names (no suffix)")
    check(set(sp_df.cell_id) == set(rna.obs_names), "Split IDs differ from data")
    counts = sp_df.partition.value_counts().to_dict()
    if exp["split"]:
        check(counts == exp["split"], f"Split counts differ: {counts}")
    split_csv = HERE / f"split_{args.dataset}.csv"
    sp_df[["cell_id", "partition"]].to_csv(split_csv, index=False)
    receipt["split"] = dict(source=split_src, counts=counts, membership_sha256=membership_sha(sp_df),
                            csv=str(split_csv), csv_sha256=sha256(split_csv))

    part = sp_df.set_index("cell_id").partition.reindex(rna.obs_names).to_numpy()
    keep = part != "test"
    rna, atac, part = rna[keep].copy(), atac[keep].copy(), part[keep]
    train_mask = part == "train"

    # S2 halves (seed 0) over training cells, ordered as in the split file
    train_ids = sp_df.cell_id[sp_df.partition == "train"].to_numpy()
    perm = np.random.default_rng(0).permutation(train_ids.size)
    half = np.empty(train_ids.size, dtype=object)
    half[perm[: train_ids.size // 2]] = "A"
    half[perm[train_ids.size // 2:]] = "B"
    halves = pd.DataFrame({"cell_id": train_ids, "s2_half": half})
    halves_csv = HERE / f"s2_halves_{args.dataset}.csv"
    halves.to_csv(halves_csv, index=False)
    receipt["s2_halves"] = dict(csv=str(halves_csv), sha256=sha256(halves_csv),
                                counts=halves.s2_half.value_counts().to_dict(),
                                rng="numpy.default_rng(0).permutation over training cell_ids in split-file order")
    half_map = halves.set_index("cell_id").s2_half

    print("[3] features", flush=True)
    X_pca, pca_info = rna_pca(rna, train_mask)
    X_lsi, lsi_info = atac_lsi(atac, train_mask)
    receipt["preprocessing"] = dict(rna=pca_info, atac=lsi_info, fitted_on="training cells only")

    for a, rep, X in ((rna, "X_pca", X_pca), (atac, "X_lsi", X_lsi)):
        a.obsm[rep] = X
        a.obs = pd.DataFrame(index=a.obs_names.copy())
    label = DATASETS[args.dataset]["label"]
    obs = pd.DataFrame({
        "cell_id": rna.obs_names.to_numpy(),
        "partition": part,
        "cell_type": ad.read_h5ad(cfg["rna"], backed="r").obs[label].reindex(rna.obs_names).astype(str).to_numpy(),
        "s2_half": half_map.reindex(rna.obs_names).fillna("").to_numpy(),
    }, index=rna.obs_names)
    rna.obs = obs.copy()
    atac.obs = obs.copy()
    rna = rna[:, rna.var["highly_variable"].to_numpy()].copy()
    atac = atac[:, [graph.has_node(p) for p in atac.var_names]].copy()
    atac.var["highly_variable"] = True
    for a in (rna, atac):
        a.var = a.var[[c for c in a.var.columns if c in ("highly_variable", "chrom", "chromStart", "chromEnd")]]
        a.uns = {}
        a.X = sp.csr_matrix(a.X, dtype=np.float32)
    rna.write_h5ad(out / "rna.h5ad", compression="gzip")
    atac.write_h5ad(out / "atac.h5ad", compression="gzip")
    receipt["label_key"] = label
    receipt["n_label_levels"] = int(obs.cell_type.nunique())

    print("[4] graphs", flush=True)
    if cfg.get("restrict_to_hvg"):
        nx.write_graphml(graph, out / "graph_original.graphml.gz")
    else:
        shutil.copyfile(cfg["graph"], out / "graph_original.graphml.gz")
    w = np.array([d["weight"] for _, _, d in graph.edges(data=True)], dtype=float)
    sg = [int(d["sign"]) for _, _, d in graph.edges(data=True)]
    receipt["graph_attributes"] = dict(weight_min=float(w.min()), weight_median=float(np.median(w)),
                                       weight_max=float(w.max()),
                                       signs={str(k): sg.count(k) for k in sorted(set(sg))})
    pairs = gene_peak_pairs(graph, genes)
    new_pairs, rw = rewire(pairs, args.graph_seed)
    check(rw["survival_fraction"] < 0.01, f"Rewired survival {rw['survival_fraction']} >= 1%")
    check(degree_signature(new_pairs) == degree_signature(pairs), "Degrees not preserved")
    check(sorted(new_pairs.values()) == sorted(pairs.values()), "Weight/sign multiset changed")
    rg = build_graph(sorted(graph.nodes), new_pairs)
    rgs = graph_stats(rg)
    check(rgs == gs, f"Rewired graph stats differ: {rgs}")
    rpath = out / f"graph_rewired_seed{args.graph_seed}.graphml.gz"
    nx.write_graphml(rg, rpath)
    rw.update(path=str(rpath), sha256=sha256(rpath), stats=rgs, graph_seed=args.graph_seed,
              weights="all original non-self weights are 1.0 and signs +1; each new pair inherits "
                      "(weight, sign) of the replaced pair at its gene end (multiset preserved)")
    rw["derived_from_canonical_sha256"] = receipt["sources"]["graph"]["sha256"]
    receipt["rewired"] = rw

    print("[5] probe edges", flush=True)
    rng = np.random.default_rng(0)
    plist = sorted(pairs)
    pos_idx = rng.choice(len(plist), size=min(args.n_probe_pos, len(plist)), replace=False)
    pos = [plist[i] for i in sorted(pos_idx)]
    glist, plist_peaks = sorted(genes), sorted(peaks_in_graph)
    neg, seen = [], set(pairs)
    while len(neg) < args.probe_neg_ratio * len(pos):
        g_, p_ = glist[rng.integers(len(glist))], plist_peaks[rng.integers(len(plist_peaks))]
        if (g_, p_) in seen:
            continue
        seen.add((g_, p_))
        neg.append((g_, p_))
    probe = pd.DataFrame(pos + neg, columns=["gene", "peak"])
    probe["label"] = [1] * len(pos) + [0] * len(neg)
    probe["sign"] = 1
    probe["in_rewired_graph"] = [int(k in new_pairs) for k in zip(probe.gene, probe.peak)]
    probe.to_csv(out / "probe_edges.csv", index=False)
    receipt["probe_edges"] = dict(path=str(out / "probe_edges.csv"), n_pos=len(pos), n_neg=len(neg),
                                  pos_in_rewired=int(probe.in_rewired_graph[probe.label == 1].sum()),
                                  rng="numpy.default_rng(0)")

    receipt["outputs"] = {p.name: dict(path=str(p), sha256=sha256(p)) for p in sorted(out.iterdir())
                          if p.suffix in (".h5ad", ".gz", ".csv")}
    receipt["shapes"] = dict(rna=list(rna.shape), atac=list(atac.shape))
    receipt["end"] = datetime.datetime.now().isoformat(timespec="seconds")
    (out / "prepare_receipt.json").write_text(json.dumps(receipt, indent=2))
    small = {k: v for k, v in receipt.items() if k not in ("outputs",)}
    (HERE / f"prepare_receipt_{args.dataset}.json").write_text(json.dumps(small, indent=2))
    print(json.dumps(dict(split=receipt["split"]["counts"], rewired_survival=rw["survival_fraction"],
                          shapes=receipt["shapes"]), indent=1))


if __name__ == "__main__":
    main()
