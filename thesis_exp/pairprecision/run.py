"""Run one config of the pair-precision sweep.

Usage: python -m thesis_exp.pairprecision.run <config.json>
       python -m thesis_exp.pairprecision.run --manifest manifest.csv --index $SLURM_ARRAY_TASK_ID
"""
import argparse
import datetime as dt
import hashlib
import json
import logging
import os
import platform
import re
import socket
import subprocess
import sys
import time
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

from . import data as D
from . import pairing as P
from .evaluate import evaluate

RUNS = "runs_canonical"  # canonical pipeline; legacy (non-canonical) runs live in outputs/runs
HYPER = dict(latent_dim=50, h_depth=2, h_dim=256, dropout=0.2,  # SCGLUEModel.__init__ defaults (0.4.1)
             lam_graph=0.02, lam_align=0.05, lr=2e-3,           # compile defaults
             neg_samples=10, val_split=0.1, data_batch_size=128,  # fit defaults
             balance_resolution=1.0, balance_cutoff=0.5, balance_power=4.0,  # estimate_balancing_weight defaults
             prob_model="NB")


def canonical(cfg: dict) -> str:
    return json.dumps(cfg, sort_keys=True, separators=(",", ":"))


def run_id(cfg: dict) -> str:
    rid = f"{cfg['setting']}_{cfg['arm']}_s{cfg['seed']}"
    if cfg.get("lam_cross") is not None:
        rid += f"_lam{cfg['lam_cross']}"
    if cfg.get("smoke"):
        rid += "_smoke"
    return rid


def u_run_id(cfg: dict) -> str:
    return run_id({**cfg, "arm": "U", "lam_cross": None})


def git_info() -> dict:
    repo = Path(__file__).resolve().parents[2]
    def g(*a):
        return subprocess.run(["git", "-C", str(repo), *a], capture_output=True, text=True).stdout.strip()
    return dict(commit=g("rev-parse", "HEAD"), branch=g("branch", "--show-current"),
                dirty=bool(g("status", "--porcelain", "--untracked-files=no")))


class EpochLog(logging.Handler):
    """Collect epochs run and restored checkpoint epoch per phase from scglue/ignite log messages."""
    def __init__(self):
        super().__init__(logging.INFO)
        self.phase = "pretrain"
        self.info = {"pretrain": {}, "fine-tune": {}}

    def emit(self, record):
        msg = record.getMessage()
        info = self.info[self.phase]
        if m := re.search(r"\[Epoch (\d+)\]", msg):
            info["epochs_run"] = max(info.get("epochs_run", 0), int(m.group(1)))
        if m := re.search(r'Restoring checkpoint "(\d+)"', msg):
            info["restored_checkpoint_epoch"] = int(m.group(1))
        if m := re.search(r"Setting `(max_epochs|patience|align_burnin|reduce_lr_patience)` = (\d+)", msg):
            info[m.group(1)] = int(m.group(2))
        if "Stop training" in msg:
            info["early_stopped"] = True


def setup_logging(run_dir: Path) -> EpochLog:
    import scglue
    scglue.config.PRINT_LOSS_INTERVAL = 1
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    fh = logging.FileHandler(run_dir / "train.log")
    fh.setFormatter(logging.Formatter("%(asctime)s %(name)s %(levelname)s %(message)s"))
    ep = EpochLog()
    for h in (fh, ep, logging.StreamHandler(sys.stdout)):
        root.addHandler(h)
    for name in list(logging.root.manager.loggerDict):  # scglue loggers may not propagate
        lg = logging.getLogger(name)
        if not lg.propagate:
            lg.addHandler(fh)
            lg.addHandler(ep)
    return ep


def configure(adata, mod, paired, dsc_weight=False):
    import scglue
    scglue.models.configure_dataset(adata, HYPER["prob_model"], use_highly_variable=True,
                                    use_rep=D.REPS[mod], use_obs_names=paired,
                                    use_dsc_weight="balancing_weight" if dsc_weight else None)


def train_canonical(rna, atac, graph, paired, seed, compile_kws, fit_common, train_dir, ep):
    """Two-stage procedure of upstream evaluation/workflow/scripts/run_GLUE.py (master), unchanged except that
    PairedSCGLUEModel replaces SCGLUEModel in paired arms. Same random_seed in both stages (unlike
    scglue.models.fit_SCGLUE, which adds 1 for fine-tuning). Edge weights/signs are read from the graph's
    "weight"/"sign" attributes by scglue 0.4.1 fit (which does not accept edge_weight=/edge_sign= keywords)."""
    import scglue
    cls = scglue.models.PairedSCGLUEModel if paired else scglue.models.SCGLUEModel
    vertices = sorted(graph.nodes)
    init = dict(latent_dim=HYPER["latent_dim"], h_depth=HYPER["h_depth"], h_dim=HYPER["h_dim"],
                dropout=HYPER["dropout"], random_seed=seed)
    adatas = {"rna": rna, "atac": atac}
    ep.phase = "pretrain"
    glue = cls(adatas, vertices, **init)
    glue.compile(**compile_kws)
    pre_fit = dict(fit_common, align_burnin=np.inf, safe_burnin=False, directory=str(train_dir / "pretrain"))
    glue.fit(adatas, graph, **pre_fit)
    glue.save(str(train_dir / "pretrain" / "final.dill"))
    rna.obsm["X_glue"] = glue.encode_data("rna", rna)
    atac.obsm["X_glue"] = glue.encode_data("atac", atac)
    bal = dict(use_rep="X_glue", resolution=HYPER["balance_resolution"], cutoff=HYPER["balance_cutoff"],
               power=HYPER["balance_power"])
    scglue.data.estimate_balancing_weight(rna, atac, **bal)
    configure(rna, "rna", paired, dsc_weight=True)
    configure(atac, "atac", paired, dsc_weight=True)
    ep.phase = "fine-tune"
    glue = cls(adatas, vertices, **init)
    glue.adopt_pretrained_model(scglue.models.load_model(str(train_dir / "pretrain" / "final.dill")))
    glue.compile(**compile_kws)
    ft_fit = dict(fit_common, directory=str(train_dir / "fine-tune"))
    glue.fit(adatas, graph, **ft_fit)
    glue.save(str(train_dir / "fine-tune" / "final.dill"))
    record = dict(model_class=cls.__name__, init_kws=init, compile_kws=compile_kws,
                  pretrain_fit_kws={k: str(v) for k, v in pre_fit.items()},
                  finetune_fit_kws={k: str(v) for k, v in ft_fit.items()},
                  balancing_kws=bal, stages_ran=["pretrain", "balancing", "fine-tune"],
                  balancing_weight_summary={m: dict(min=float(a.obs["balancing_weight"].min()),
                                                    median=float(a.obs["balancing_weight"].median()),
                                                    max=float(a.obs["balancing_weight"].max()))
                                            for m, a in adatas.items()},
                  use_dsc_weight_finetune={m: a.uns[scglue.config.ANNDATA_KEY]["use_dsc_weight"]
                                           for m, a in adatas.items()})
    return glue, record


def check_partial_pairing(rna, atac, n_pairs) -> dict:
    """Confirm upstream AnnDataset aligns shared obs_names and flags the rest as unpaired."""
    import scglue
    from scglue.models.data import AnnDataset
    key = scglue.config.ANNDATA_KEY
    ds = AnnDataset([rna, atac], [rna.uns[key], atac.uns[key]], mode="train")
    both = int(ds.shuffle_pmsk.all(axis=1).sum())
    res = dict(view_size=int(ds.size), expected_view_size=rna.n_obs + atac.n_obs - n_pairs,
               rows_with_both=both, expected_rows_with_both=n_pairs)
    # rows flagged as paired must actually index the same obs_name in both modalities
    sel = ds.shuffle_pmsk.all(axis=1)
    ri, ai = ds.shuffle_idx[sel, 0], ds.shuffle_idx[sel, 1]
    res["paired_rows_share_name"] = bool(np.all(rna.obs_names[ri] == atac.obs_names[ai]))
    res["pass"] = (res["view_size"] == res["expected_view_size"] and both == n_pairs
                   and res["paired_rows_share_name"])
    return res


def encode(model, adata, mod):
    configure(adata, mod, paired=False)
    return model.encode_data(mod, adata)


def main_cfg(cfg: dict) -> dict:
    import scglue
    import torch
    t0 = time.time()
    start = dt.datetime.now().astimezone().isoformat()
    rid = run_id(cfg)
    run_dir = D.out_root() / RUNS / rid
    receipt_path = run_dir / "receipt.json"
    if receipt_path.exists() and json.loads(receipt_path.read_text()).get("status") == "complete":
        print(f"{rid}: already complete, skipping")
        return json.loads(receipt_path.read_text())
    run_dir.mkdir(parents=True, exist_ok=True)
    resolved = {**cfg, "run_id": rid, "hyper": HYPER,
                "pipeline": "canonical",
                "inputs": dict(cache=str(D.cache_dir()), graph=str(D.GRAPH), split=str(D.SPLIT))}
    text = canonical(resolved)
    chash = hashlib.sha256(text.encode()).hexdigest()
    (run_dir / "config_resolved.json").write_text(json.dumps(resolved, indent=1, sort_keys=True))
    (run_dir / "config.sha256").write_text(chash + "\n")
    ep = setup_logging(run_dir)
    seed, arm, setting = cfg["seed"], cfg["arm"], cfg["setting"]
    paired = arm != "U"

    cohort = D.load_cohort()
    rna_ids, atac_ids = D.training_ids(cohort, setting, cfg.get("smoke_n") if cfg.get("smoke") else None)
    rna = D.subset(cohort["rna"], rna_ids)
    atac = D.subset(cohort["atac"], atac_ids)
    type_of = cohort["rna"].obs.set_index("cell_id")["cell_type"]

    u_z = None
    if arm in P.NEEDS_U:
        u_dir = D.out_root() / RUNS / u_run_id(cfg)
        with np.load(u_dir / "embeddings_train.npz", allow_pickle=True) as f:
            u_z = {m: pd.DataFrame(f[f"z_{m}"], index=f[f"id_{m}"]) for m in ("rna", "atac")}
    pairs = P.make_pairs(arm, setting, seed, rna_ids, atac_ids,
                         rna_pca=rna.obsm["X_pca"], cell_type=rna.obs.cell_type.to_numpy(),
                         u_z_rna=None if u_z is None else u_z["rna"].loc[rna_ids].to_numpy(),
                         u_z_atac=None if u_z is None else u_z["atac"].loc[atac_ids].to_numpy())
    pairs.to_csv(run_dir / "pairs.csv.gz", index=False)
    diag = P.diagnostics(pairs, rna.n_obs, atac.n_obs, type_of,
                         None if u_z is None else u_z["rna"], None if u_z is None else u_z["atac"])
    (run_dir / "pairing_diagnostics.json").write_text(json.dumps(diag, indent=1))
    rna, atac = P.apply_names(rna, atac, pairs)
    for a, m in ((rna, "rna"), (atac, "atac")):
        configure(a, m, paired)
    pp_check = check_partial_pairing(rna, atac, len(pairs)) if paired else None
    if pp_check is not None and not pp_check["pass"]:
        raise RuntimeError(f"Partial pairing check failed: {pp_check}")

    graph = nx.read_graphml(D.GRAPH)
    D.verify_graph(graph)
    compile_kws = dict(lam_graph=HYPER["lam_graph"], lam_align=HYPER["lam_align"], lr=HYPER["lr"])
    if paired and cfg.get("lam_cross") is not None:
        compile_kws.update(lam_joint_cross=cfg["lam_cross"], lam_real_cross=cfg["lam_cross"])
    fit_common = dict(neg_samples=HYPER["neg_samples"], val_split=HYPER["val_split"],
                      data_batch_size=HYPER["data_batch_size"])
    if cfg.get("max_epochs"):
        fit_common.update(max_epochs=cfg["max_epochs"], patience=None, reduce_lr_patience=None)
    model, procedure = train_canonical(rna, atac, graph, paired, seed, compile_kws, fit_common,
                                       run_dir / "train", ep)
    effective = {k: getattr(model.trainer, k) for k in
                 ("lam_graph", "lam_align", "lam_joint_cross", "lam_real_cross", "lam_cos") if hasattr(model.trainer, k)}

    # Embeddings: all training-partition cells (U: needed for Leiden / diagnostics) and validation cells.
    tr = {m: cohort[m][cohort[m].obs.partition.to_numpy() == "train"].copy() for m in ("rna", "atac")}
    va = {m: cohort[m][cohort[m].obs.partition.to_numpy() == "validation"].copy() for m in ("rna", "atac")}
    z_tr = {m: encode(model, tr[m], m) for m in tr}
    z_va = {m: encode(model, va[m], m) for m in va}
    np.savez_compressed(run_dir / "embeddings_train.npz",
                        **{f"z_{m}": z_tr[m] for m in tr}, **{f"id_{m}": tr[m].obs.cell_id.to_numpy() for m in tr})
    np.savez_compressed(run_dir / "embeddings_validation.npz",
                        **{f"z_{m}": z_va[m] for m in va}, **{f"id_{m}": va[m].obs.cell_id.to_numpy() for m in va})
    if not np.array_equal(va["rna"].obs.cell_id.to_numpy(), va["atac"].obs.cell_id.to_numpy()):
        raise RuntimeError("Validation cells not row-aligned")
    metrics = evaluate(z_va["rna"], z_va["atac"], va["rna"].obs.cell_type.to_numpy(),
                       va["atac"].obs.cell_type.to_numpy(), va["rna"].obsm["X_pca"], va["atac"].obsm["X_lsi"])
    metrics = {k: float(v) for k, v in metrics.items()}
    (run_dir / "metrics_validation.json").write_text(json.dumps(metrics, indent=1))

    hw = dict(hostname=socket.gethostname(), slurm_job_id=os.environ.get("SLURM_JOB_ID"),
              slurm_array_task_id=os.environ.get("SLURM_ARRAY_TASK_ID"),
              cpus=os.environ.get("SLURM_CPUS_PER_TASK"), python=platform.python_version(),
              torch=torch.__version__, cuda=torch.version.cuda, scglue=scglue.__version__,
              device=str(model.net.device),
              gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
    receipt = dict(status="complete", run_id=rid, git=git_info(), config_sha256=chash, seed=seed,
                   setting=setting, arm=arm, start_time=start, end_time=dt.datetime.now().astimezone().isoformat(),
                   wall_seconds=time.time() - t0, hardware=hw, training=ep.info, effective_lambdas=effective,
                   procedure=procedure,
                   partial_pairing_check=pp_check, pairing_diagnostics=diag, validation_metrics=metrics,
                   n_train=dict(rna=int(rna.n_obs), atac=int(atac.n_obs)),
                   artifacts={p.name: str(p) for p in sorted(run_dir.iterdir()) if p.is_file()} |
                   {"train_dir": str(run_dir / "train")})
    receipt_path.write_text(json.dumps(receipt, indent=1, default=str))
    print(json.dumps(dict(run=rid, **metrics), indent=1))
    return receipt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config", nargs="?")
    ap.add_argument("--manifest")
    ap.add_argument("--index", type=int)
    args = ap.parse_args()
    if args.manifest:
        row = pd.read_csv(args.manifest).iloc[args.index]
        path = Path(args.manifest).parent / row["config"]
    else:
        path = Path(args.config)
    cfg = json.loads(Path(path).read_text())
    main_cfg(cfg)


if __name__ == "__main__":
    main()
