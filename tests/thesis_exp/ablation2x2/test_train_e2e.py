r"""End-to-end CPU test of thesis_exp/ablation2x2/train.py on tiny synthetic inputs."""
import json
import os
import pathlib
import subprocess
import sys

import anndata as ad
import networkx as nx
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

HERE = pathlib.Path(__file__).resolve().parent
EXP = HERE.parents[2] / "thesis_exp/ablation2x2"
sys.path.insert(0, str(EXP))


def _inputs(d: pathlib.Path):
    import importlib.util
    spec = importlib.util.spec_from_file_location("prep", EXP / "prepare.py")
    prep = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(prep)

    rs = np.random.RandomState(0)
    n, ng, npk, k = 240, 30, 90, 3
    ct = rs.randint(0, k, size=n)
    cells = [f"cell{i}" for i in range(n)]
    part = np.array(["train"] * 180 + ["validation"] * 60)
    half = np.array(["A", "B"] * 90 + [""] * 60)
    obs = pd.DataFrame({"cell_id": cells, "partition": part,
                        "cell_type": [f"t{c}" for c in ct], "s2_half": half}, index=cells)
    genes = [f"g{i}" for i in range(ng)]
    peaks = [f"p{i}" for i in range(npk)]
    lam_r = rs.gamma(2, 1, size=(k, ng))
    lam_a = rs.gamma(1, .3, size=(k, npk))
    rna = ad.AnnData(sp.csr_matrix(rs.poisson(lam_r[ct]).astype(np.float32)), obs=obs.copy(),
                     var=pd.DataFrame({"highly_variable": True}, index=genes))
    atac = ad.AnnData(sp.csr_matrix(rs.poisson(lam_a[ct]).astype(np.float32)), obs=obs.copy(),
                      var=pd.DataFrame({"highly_variable": True}, index=peaks))
    train = part == "train"
    rna.obsm["X_pca"], _ = prep.rna_pca(rna, train, n_comps=10)
    atac.obsm["X_lsi"], _ = prep.atac_lsi(atac, train, n_comps=10, n_iter=2)
    d.mkdir(parents=True, exist_ok=True)
    rna.write_h5ad(d / "rna.h5ad")
    atac.write_h5ad(d / "atac.h5ad")
    pairs = {(genes[j % ng], p): (1.0, 1) for j, p in enumerate(peaks)}
    pairs.update({(genes[(j * 7 + 3) % ng], p): (1.0, 1) for j, p in enumerate(peaks)})
    nx.write_graphml(prep.build_graph(sorted(genes + peaks), pairs), d / "graph_original.graphml.gz")
    new, _ = prep.rewire(pairs, 0, swaps_per_edge=5, max_survival=0.5)
    nx.write_graphml(prep.build_graph(sorted(genes + peaks), new), d / "graph_rewired_seed0.graphml.gz")
    pos = list(pairs)[:20]
    neg = [(g, p) for g in genes[:10] for p in peaks[:20] if (g, p) not in pairs][:60]
    probe = pd.DataFrame(pos + neg, columns=["gene", "peak"])
    probe["label"] = [1] * len(pos) + [0] * len(neg)
    probe["sign"] = 1
    probe["in_rewired_graph"] = [int(x in new) for x in zip(probe.gene, probe.peak)]
    probe.to_csv(d / "probe_edges.csv", index=False)


@pytest.mark.parametrize("setting, cond, mp, w, graph", [
    ("S1", "C1", True, 1.0, "graph_original.graphml.gz"),
    ("S2", "C4", False, 0.0, "graph_original.graphml.gz"),
    ("S1", "C6", False, 1.0, "graph_rewired_seed0.graphml.gz"),
])
def test_train_end_to_end(tmp_path, setting, cond, mp, w, graph):
    inp = tmp_path / "inputs"
    _inputs(inp)
    out = tmp_path / "run"
    cfg = dict(run_id=f"t_{setting}_{cond}", dataset="toy", setting=setting, condition=cond, seed=0,
               message_passing=mp, graph_nll_weight=w, graph="x", graph_file=graph,
               inputs_dir=str(inp), output_dir=str(out),
               smoke=dict(max_epochs=2, max_train_cells=100), hyperparameters="defaults",
               # toy embeddings after 2 epochs fall below the default cosine cutoff (0.5), which makes
               # upstream estimate_balancing_weight return NaN; real runs use upstream defaults
               balance_kws=dict(cutoff=-1.0))
    cpath = tmp_path / "cfg.json"
    cpath.write_text(json.dumps(cfg))
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1")
    res = subprocess.run([sys.executable, str(EXP / "train.py"), str(cpath)],
                         capture_output=True, text=True, env=env, cwd=tmp_path)
    assert res.returncode == 0, res.stdout[-3000:] + res.stderr[-3000:]
    rec = json.loads((out / "receipt.json").read_text())
    assert rec["status"] == "completed"
    assert set(rec["stages"]) == {"pretrain", "fine-tune"}
    met = json.loads((out / "metrics.json").read_text())
    for k in ("foscttm", "mean_average_precision", "probe_nll_pos", "probe_auroc"):
        assert np.isfinite(met[k])
    ep = pd.read_csv(out / "epochs.csv")
    assert {"train_g_nll", "val_g_nll", "train_w_g_nll", "train_dsc_loss"} <= set(ep.columns)
    if w == 0.0:
        assert (ep.train_w_g_nll == 0).all()
    n_rna, n_atac = rec["n_train_cells"]["rna"], rec["n_train_cells"]["atac"]
    assert n_rna == n_atac == (90 if setting == "S2" else 100)
    assert rec["n_val_cells"] == 60
    # canonical run_GLUE.py configuration
    ra = rec["resolved_args"]
    assert ra["trainer"]["lam_align"] == 0.05 and ra["trainer"]["lam_graph"] == 0.02
    assert ra["trainer"]["lr"] == 2e-3 and ra["trainer"]["optim"] == "RMSprop"
    assert ra["init_kws"]["latent_dim"] == 50 and ra["init_kws"]["dropout"] == 0.2
    assert ra["random_seed"] == {"pretrain": 0, "finetune": 0}  # fit_SCGLUE would give 1
    assert ra["pretrain_fit"]["align_burnin"] == "inf" and ra["pretrain_fit"]["safe_burnin"] is False
    assert ra["dataset_config"]["rna"]["use_dsc_weight"] == "balancing_weight"
    assert ra["trainer"]["message_passing"] is mp and ra["trainer"]["graph_nll_weight"] == w
