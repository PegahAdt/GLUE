import pathlib
import sys

import networkx as nx
import numpy as np
import pandas as pd
import sklearn.metrics

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "thesis_exp" / "heldout"))
import evaluate_scores as es  # noqa: E402
import folds  # noqa: E402
import train  # noqa: E402


def test_auroc_auprc_match_sklearn_with_ties():
    rng = np.random.default_rng(0)
    y = rng.random(500) < 0.3
    s = np.round(rng.random(500) + 0.3 * y, 1)  # many ties
    assert np.isclose(es.auroc(y, s), sklearn.metrics.roc_auc_score(y, s))
    assert np.isclose(es.auprc(y, s), sklearn.metrics.average_precision_score(y, s))


def _toy_pairs():
    rng = np.random.default_rng(1)
    rows = []
    for g in range(40):
        for j in range(rng.integers(1, 12)):
            rows.append((f"g{g}", f"p{g}_{j}", int(rng.integers(0, 300_000))))
    return pd.DataFrame(rows, columns=["gene", "peak", "dist"])


def test_folds_balanced_and_spread():
    p = _toy_pairs()
    p["fold"] = folds.assign_folds(p, k=5, seed=0)
    sizes = p["fold"].value_counts()
    assert sizes.max() - sizes.min() <= 1
    rep = folds.spread_report(p)
    assert rep["genes_with_max_spread"] == rep["genes"]
    assert (folds.assign_folds(p, k=5, seed=0) == p["fold"].to_numpy()).all()


def test_fold_graph_removes_both_directions_keeps_vertices_and_self_loops():
    p = _toy_pairs()
    p["fold"] = folds.assign_folds(p, k=5, seed=0)
    g = nx.DiGraph()
    for gene, peak in p[["gene", "peak"]].itertuples(index=False):
        g.add_edge(gene, peak, weight=1.0, sign=1)
        g.add_edge(peak, gene, weight=1.0, sign=1)
    for v in list(g.nodes):
        g.add_edge(v, v, weight=1.0, sign=1)
    h, n = train.fold_graph(g, p, 2)
    held = p[p["fold"] == 2]
    assert n == 2 * len(held)
    assert set(h.nodes) == set(g.nodes)
    assert all(h.has_edge(v, v) for v in g.nodes)
    for gene, peak in held[["gene", "peak"]].itertuples(index=False):
        assert not h.has_edge(gene, peak) and not h.has_edge(peak, gene)
    kept = p[p["fold"] != 2]
    for gene, peak in kept[["gene", "peak"]].itertuples(index=False):
        assert h.has_edge(gene, peak) and h.has_edge(peak, gene)
    h0, n0 = train.fold_graph(g, p, None)
    assert n0 == 0 and nx.utils.graphs_equal(h0, g)
