#!/usr/bin/env python
r"""
Write thesis_exp/ablation2x2/config_check.json: proof that runs follow the
canonical thesis GLUE configuration (upstream run_GLUE.py + config.yaml).

Usage: python check_config.py <run_dir> [<run_dir> ...]
(one or more real run directories, e.g. outputs/canonical/shareseq_S1_C1_seed0)
"""
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from summarize import restored_epoch  # noqa: E402

CANONICAL = dict(
    init_kws=dict(latent_dim=50, h_depth=2, h_dim=256, dropout=0.2),
    trainer=dict(lam_graph=0.02, lam_align=0.05, lr=0.002, optim="RMSprop", lam_data=1.0, lam_kl=1.0),
    fit=dict(neg_samples=10, val_split=0.1, data_batch_size=128),
    balance_kws=dict(resolution=1.0, cutoff=0.5, power=4.0),
    canonical_graph_sha256=dict(  # canonical files named in the canonical-configuration note
        shareseq="4eb79675fa9c2de1d62356a3cc9d92eeecfea00ba9ddcf267c3cab6127495637",
    ),
    expected_graph=dict(
        shareseq=dict(vertices=47464, pairs=45650, nonself=91300, loops=47464),
        pbmc=dict(vertices=15205, pairs=13493, nonself=26986, loops=15205),
    ),
)
ALLOWED_DEVIATIONS = {
    "message_passing": "task flag (C2, C4, C6: False)",
    "graph_nll_weight": "task flag (C3, C4: 0.0)",
    "graph": "task condition (C5, C6: degree-preserving rewiring of the canonical graph, seed 0)",
    "setting": "task setting S2: RNA from training half A, ATAC from half B",
}


def sha256(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def measure_graph(path):
    import networkx as nx
    import numpy as np
    g = nx.read_graphml(path)
    w = np.array([d["weight"] for _, _, d in g.edges(data=True)], dtype=float)
    sg = [int(d["sign"]) for _, _, d in g.edges(data=True)]
    loops = sum(1 for u, v in g.edges() if u == v)
    return dict(measured_from=str(path), sha256=sha256(path), weight_min=float(w.min()),
                weight_median=float(np.median(w)), weight_max=float(w.max()),
                signs={str(k): sg.count(k) for k in sorted(set(sg))},
                vertices=g.number_of_nodes(), loops=loops, directed_nonself=g.number_of_edges() - loops,
                pairs=len({frozenset((u, v)) for u, v in g.edges() if u != v}))


def main():
    problems, runs = [], []
    data = {}
    for ds in ("shareseq", "pbmc"):
        p = HERE / f"prepare_receipt_{ds}.json"
        r = json.loads(p.read_text())
        g = r["verified"]["graph"]
        exp = CANONICAL["expected_graph"][ds]
        if any(g[k] != v for k, v in exp.items()):
            problems.append(f"{ds}: graph counts {g} != {exp}")
        # always measured from the graph file the runs actually load
        attrs = measure_graph(pathlib.Path("/scratch/paa40/glue_thesis_exp/ablation2x2/outputs/inputs")
                              / ds / "graph_original.graphml.gz")
        if ds in CANONICAL["canonical_graph_sha256"] and \
                attrs["sha256"] != CANONICAL["canonical_graph_sha256"][ds]:
            problems.append(f"{ds}: loaded graph is not a verbatim copy of the canonical file")
        if attrs is None:
            problems.append(f"{ds}: graph attributes unavailable")
        elif not (attrs["weight_min"] == attrs["weight_max"] == 1.0 and set(attrs["signs"]) == {"1"}):
            problems.append(f"{ds}: weights/signs not all 1/+1: {attrs}")
        if ds in CANONICAL["canonical_graph_sha256"] and \
                r["sources"]["graph"]["sha256"] != CANONICAL["canonical_graph_sha256"][ds]:
            problems.append(f"{ds}: graph file sha differs from canonical")
        data[ds] = dict(
            files=r["sources"], canonical_graph=r.get("canonical_graph"), derived_graph=r.get("derived_graph"),
            counts_source=r.get("counts_source", "X"),
            counts_reference_identical=r.get("counts_reference_identical"),
            graph_counts=g, graph_attributes=attrs, split=r["split"], s2_halves=r["s2_halves"],
            preprocessing=dict(
                rna="normalize_total(target=median train total) -> HVG (2000) -> log1p -> scale(max_value=10, "
                    "train mean/SD) -> PCA 100 (arpack, fitted on train, val projected)",
                atac="TF-IDF (IDF from train) -> l1 -> log1p(x*1e4) -> randomized SVD 100, n_iter=15 (fitted on "
                     "train, val projected) -> per-cell standardization; all peaks (use_highly_variable=False)",
                details=r["preprocessing"], fitted_on_training_cells_only=True,
                test_cells_dropped_before_preprocessing=True),
            rewired=dict((k, r["rewired"][k]) for k in ("survival_fraction", "surviving_pairs", "graph_seed",
                                                        "sha256", "weights")
                         if k in r["rewired"]) | dict(
                derived_from_canonical_sha256=r["rewired"].get("derived_from_canonical_sha256",
                                                               r["sources"]["graph"]["sha256"])),
        )
    for rd in map(pathlib.Path, sys.argv[1:]):
        rec = json.loads((rd / "receipt.json").read_text())
        ra = rec.get("resolved_args")
        if ra is None:
            problems.append(f"{rd.name}: no resolved_args (non-canonical fit_SCGLUE run)")
            continue
        for k, v in CANONICAL["init_kws"].items():
            if ra["init_kws"][k] != v:
                problems.append(f"{rd.name}: init {k}={ra['init_kws'][k]}")
        for k, v in CANONICAL["trainer"].items():
            if ra["trainer"][k] != v:
                problems.append(f"{rd.name}: trainer {k}={ra['trainer'][k]}")
        for k, v in CANONICAL["fit"].items():
            if ra["finetune_fit"].get(k) != v or ra["pretrain_fit"].get(k) != v:
                problems.append(f"{rd.name}: fit {k}")
        if ra["balance_kws"] != CANONICAL["balance_kws"]:
            problems.append(f"{rd.name}: balance_kws {ra['balance_kws']}")
        if ra["random_seed"]["pretrain"] != ra["random_seed"]["finetune"]:
            problems.append(f"{rd.name}: fine-tune seed differs from pretrain seed")
        stages = rec.get("stages", {})
        for s, info in stages.items():  # from disk: receipts of commit baead07 hold pretrain's epoch for both
            info["restored_checkpoint_epoch"] = restored_epoch(rd / "train" / s)
        both = {"pretrain", "fine-tune"} <= set(stages)
        bal = all(v["n_nonfinite"] == 0 for v in rec.get("balancing_weight", {}).values())
        dsc = all(c.get("use_dsc_weight") == "balancing_weight" for c in ra["dataset_config"].values())
        if not (both and bal and dsc and rec["status"] == "completed"):
            problems.append(f"{rd.name}: stages/balancing incomplete")
        if any(v.get("use_obs_names") for v in ra["dataset_config"].values()):
            problems.append(f"{rd.name}: use_obs_names set (pairing leak)")
        runs.append(dict(run=rd.name, commit=rec["git"]["commit"], dirty=rec["git"]["dirty"],
                         resolved_args=ra, stages=stages, balancing_weight=rec.get("balancing_weight"),
                         both_stages_ran=both, balancing_ran=bal and dsc, smoke=rd.parent.name.startswith("smoke")))
    if not runs:
        problems.append("no canonical run receipts given")
    out = dict(
        compliant=not problems, problems=problems,
        reference="upstream evaluation/workflow/scripts/run_GLUE.py + evaluation/config/config.yaml (master)",
        data=data, runs=runs,
        intentional_deviations=ALLOWED_DEVIATIONS,
        procedural_notes=[
            "run_GLUE.py passes fit(edge_weight='weight', edge_sign='sign'); scglue 0.4.1 SCGLUEModel.fit has no "
            "such parameters (TypeError). GraphDataset.graph2triplet always reads the 'weight'/'sign' attributes, "
            "so omitting them is equivalent.",
            "run_GLUE.py reloads the pretrained model from final.dill before adopt_pretrained_model; train.py "
            "does the same (scglue.models.load_model).",
            "PCA uses sklearn PCA(svd_solver='arpack', random_state=0) fitted on training cells instead of "
            "sc.tl.pca(svd_solver='auto') on all cells, so the basis can be fitted on training cells only.",
            "PBMC: the canonical guidance.graphml.gz is the full prior (136,289 vertices); the modelled graph is "
            "its subgraph induced on the 2,000 HVGs + linked peaks (15,205 vertices), verified identical to the "
            "thesis pipeline's sub.graphml.gz. This is the graph run_GLUE.py receives in the benchmark.",
        ],
    )
    (HERE / "config_check.json").write_text(json.dumps(out, indent=2, default=str))
    print(json.dumps(dict(compliant=out["compliant"], problems=problems, n_runs=len(runs)), indent=1))


if __name__ == "__main__":
    main()
