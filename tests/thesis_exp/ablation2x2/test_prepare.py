r"""Tests for the rewiring and split helpers in thesis_exp/ablation2x2/prepare.py."""
import importlib.util
import pathlib

import numpy as np

PREP = pathlib.Path(__file__).resolve().parents[3] / "thesis_exp/ablation2x2/prepare.py"
spec = importlib.util.spec_from_file_location("ablation2x2_prepare", PREP)
prepare = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prepare)


def _pairs(n_gene=200, n_peak=2000, seed=0):
    rng = np.random.default_rng(seed)
    out = {}
    for j in range(n_peak):
        for g in rng.choice(n_gene, size=rng.integers(1, 4), replace=False):
            out[(f"g{g}", f"p{j}")] = (1.0, 1)
    return out


def test_rewire_preserves_degrees_and_attrs():
    pairs = _pairs()
    # density here is ~1%, so survival can only approach ~1%; use a 5% target
    new, info = prepare.rewire(pairs, seed=0, max_survival=0.05)
    assert prepare.degree_signature(new) == prepare.degree_signature(pairs)
    assert sorted(new.values()) == sorted(pairs.values())
    assert len(new) == len(pairs)
    assert info["survival_fraction"] < 0.05
    again, _ = prepare.rewire(pairs, seed=0, max_survival=0.05)
    assert again == new  # deterministic given the seed


def test_build_graph_roundtrip():
    pairs = _pairs()
    genes = {g for g, _ in pairs}
    vertices = sorted(genes | {p for _, p in pairs})
    g = prepare.build_graph(vertices, pairs)
    st = prepare.graph_stats(g)
    assert st["loops"] == len(vertices)
    assert st["pairs"] == len(pairs)
    assert st["nonself"] == 2 * len(pairs)
    assert prepare.gene_peak_pairs(g, genes) == pairs


def test_deterministic_split():
    ids = [f"cell{i:04d}" for i in range(1000)][::-1]
    df = prepare.deterministic_split(ids)
    counts = df.partition.value_counts().to_dict()
    assert counts == {"train": 810, "validation": 90, "test": 100}
    # Brief procedure: sorted ids, default_rng(0).permutation
    perm = np.random.default_rng(0).permutation(1000)
    srt = np.array(sorted(ids))
    assert set(df.cell_id[df.partition == "train"]) == set(srt[perm[:810]])
    assert df.equals(prepare.deterministic_split(list(reversed(ids))))
