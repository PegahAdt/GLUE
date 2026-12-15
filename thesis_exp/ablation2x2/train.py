#!/usr/bin/env python
r"""
One ablation2x2 fit, driven by a JSON config (see ``make_configs.py``).

Training is unpaired: training cells only, modality-specific obs_names
(``<cell>_RNA`` / ``<cell>_ATAC``), no ``use_obs_names``, no labels. The model
is fitted with the canonical thesis configuration: the explicit two-stage
procedure of upstream ``evaluation/workflow/scripts/run_GLUE.py`` with the
``evaluation/config/config.yaml`` values (pretrain -> balancing weights -> new
model + adopt_pretrained_model -> fine-tune; lam_align 0.05). Only
``message_passing`` (init) and ``graph_nll_weight`` (compile) vary.

Outputs (under the config's ``output_dir``): resolved_config.json (+ .sha256),
epochs.csv, metrics.json, latents_val.npz, feature_embedding.npy,
train/ (checkpoints, tensorboard, *.dill), receipt.json.
"""
import argparse
import datetime
import hashlib
import json
import logging
import os
import pathlib
import platform
import re
import socket
import subprocess
import sys
import time

import anndata as ad
import networkx as nx
import numpy as np
import pandas as pd
import torch

import scglue
from scglue.models.base import Trainer

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from evaluate import graph_probe_metrics, integration_metrics  # noqa: E402


def canonical(cfg):
    return json.dumps(cfg, sort_keys=True, separators=(",", ":"))


def git_info():
    def run(*a):
        return subprocess.run(["git", "-C", str(HERE), *a], capture_output=True, text=True).stdout.strip()
    return dict(commit=run("rev-parse", "HEAD"), branch=run("branch", "--show-current"),
                dirty=bool(run("status", "--porcelain", "--untracked-files=no")))


def hardware():
    hw = dict(host=socket.gethostname(), platform=platform.platform(), python=sys.version.split()[0],
              torch=torch.__version__, cuda_available=torch.cuda.is_available(),
              slurm_job_id=os.environ.get("SLURM_JOB_ID"),
              slurm_array=f"{os.environ.get('SLURM_ARRAY_JOB_ID')}_{os.environ.get('SLURM_ARRAY_TASK_ID')}",
              cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
              cpus=os.environ.get("SLURM_CPUS_PER_TASK"))
    if torch.cuda.is_available():
        hw["gpu"] = torch.cuda.get_device_name(0)
        hw["gpu_mem_total_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 2**30, 2)
    return hw


class EpochRecorder:
    r"""Records per-epoch train/val loss components for every fit stage."""

    def __init__(self):
        self.rows, self.stage, self._last_epoch = [], -1, None
        self.stage_names = ["pretrain", "fine-tune"]
        self.t0 = None

    def install(self):
        rec = self
        orig = Trainer.report_metrics

        def report_metrics(trainer, train_state, val_state):
            if train_state.epoch == 1 or rec._last_epoch is None or train_state.epoch < rec._last_epoch:
                rec.stage += 1
            rec._last_epoch = train_state.epoch
            row = dict(stage=rec.stage_names[rec.stage] if rec.stage < 2 else f"stage{rec.stage}",
                       epoch=train_state.epoch, wall_s=round(time.time() - rec.t0, 2),
                       lr=trainer.vae_optim.param_groups[0]["lr"])
            row.update({f"train_{k}": float(v) for k, v in train_state.metrics.items()})
            if val_state is not None:
                row.update({f"val_{k}": float(v) for k, v in val_state.metrics.items()})
            # weighted contributions to vae_loss / gen_loss
            K = len(trainer.net.keys)
            w_nll = getattr(trainer, "graph_nll_weight", 1.0)
            for split in ("train", "val"):
                if f"{split}_g_nll" not in row:
                    continue
                row[f"{split}_w_g_nll"] = trainer.lam_graph * K * w_nll * row[f"{split}_g_nll"]
                row[f"{split}_w_g_kl"] = trainer.lam_graph * K * trainer.lam_kl * row[f"{split}_g_kl"]
                for k in trainer.net.keys:
                    row[f"{split}_w_x_{k}_elbo"] = (trainer.lam_data * trainer.modality_weight[k]
                                                    * row[f"{split}_x_{k}_elbo"])
                row[f"{split}_w_dsc_loss"] = trainer.lam_align * row[f"{split}_dsc_loss"]
            rec.rows.append(row)
            return orig(trainer, train_state, val_state)

        Trainer.report_metrics = report_metrics


class RestoreCapture(logging.Handler):
    def __init__(self):
        super().__init__()
        self.restored, self.messages = [], []

    def emit(self, record):
        msg = record.getMessage()
        m = re.search(r'Restoring checkpoint "(\d+)"', msg)
        if m:
            self.restored.append(int(m.group(1)))
        if "checkpoint" in msg.lower() or "earlystop" in msg.lower():
            self.messages.append(msg)


class AutoCapture(logging.Handler):
    r"""Captures scglue's AUTO-resolved fit settings ("Setting `x` = n"), per stage."""

    def __init__(self):
        super().__init__()
        self.settings = []

    def emit(self, record):
        m = re.search(r"Setting `(\w+)` = (\S+)", record.getMessage())
        if m:
            self.settings.append([m.group(1), m.group(2)])


def restored_epoch(stage_dir):
    r"""Epoch of the checkpoint EarlyStopping restored (the latest one kept), or None."""
    ck = [int(p.stem.split("_")[1]) for p in pathlib.Path(stage_dir).glob("checkpoint_*.pt")]
    return max(ck) if ck else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config", type=pathlib.Path)
    args = ap.parse_args()
    cfg = json.loads(args.config.read_text())
    start = datetime.datetime.now().isoformat(timespec="seconds")
    out = pathlib.Path(cfg["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    (out / "resolved_config.json").write_text(json.dumps(cfg, indent=2, sort_keys=True))
    cfg_hash = hashlib.sha256(canonical(cfg).encode()).hexdigest()
    (out / "resolved_config.sha256").write_text(cfg_hash + "\n")
    receipt = dict(run_id=cfg["run_id"], status="running", git=git_info(), config_sha256=cfg_hash,
                   config_path=str(args.config), seed=cfg["seed"], start=start, hardware=hardware(),
                   scglue_file=scglue.__file__)
    (out / "receipt.json").write_text(json.dumps(receipt, indent=2))

    inp = pathlib.Path(cfg["inputs_dir"])
    rna = ad.read_h5ad(inp / "rna.h5ad")
    atac = ad.read_h5ad(inp / "atac.h5ad")
    graph = nx.read_graphml(inp / cfg["graph_file"])
    probe = pd.read_csv(inp / "probe_edges.csv")

    # ---------------------------------------------------------------- training cells
    part = rna.obs["partition"].to_numpy()
    half = rna.obs["s2_half"].to_numpy()
    if cfg["setting"] == "S1":
        rna_pool = atac_pool = np.flatnonzero(part == "train")
    elif cfg["setting"] == "S2":
        rna_pool = np.flatnonzero((part == "train") & (half == "A"))
        atac_pool = np.flatnonzero((part == "train") & (half == "B"))
    else:
        raise ValueError(cfg["setting"])
    smoke = cfg.get("smoke") or {}
    if smoke.get("max_train_cells"):
        rs = np.random.default_rng(0)
        n = smoke["max_train_cells"]
        rna_pool = np.sort(rs.choice(rna_pool, size=min(n, rna_pool.size), replace=False))
        atac_pool = np.sort(rs.choice(atac_pool, size=min(n, atac_pool.size), replace=False))

    def train_view(adata, idx, suffix):
        a = adata[idx].copy()
        a.obs = pd.DataFrame(index=[f"{c}{suffix}" for c in a.obs_names])  # drop labels/partition
        return a

    rna_tr = train_view(rna, rna_pool, "_RNA")
    atac_tr = train_view(atac, atac_pool, "_ATAC")
    assert not set(rna_tr.obs_names) & set(atac_tr.obs_names)
    scglue.models.configure_dataset(rna_tr, "NB", use_highly_variable=True, use_rep="X_pca")
    scglue.models.configure_dataset(atac_tr, "NB", use_highly_variable=True, use_rep="X_lsi")

    # ---------------------------------------------------------------- fit
    scglue.config.ALLOW_TRAINING_INTERRUPTION = False
    rec = EpochRecorder()
    rec.install()
    cap = RestoreCapture()
    logging.getLogger("EarlyStopping").addHandler(cap)
    auto = AutoCapture()
    logging.getLogger("SCGLUEModel").addHandler(auto)
    # Canonical thesis configuration = upstream evaluation/workflow/scripts/run_GLUE.py with
    # evaluation/config/config.yaml values (lam_align 0.05). Explicit two-stage procedure
    # (NOT fit_SCGLUE, which adds 1 to the fine-tune random seed).
    init_kws = dict(latent_dim=50, h_depth=2, h_dim=256, dropout=0.2, random_seed=cfg["seed"],
                    message_passing=cfg["message_passing"])  # ablation flag
    compile_kws = dict(lam_graph=0.02, lam_align=0.05, lr=2e-3,
                       graph_nll_weight=cfg["graph_nll_weight"])  # ablation flag
    # run_GLUE.py also passes edge_weight="weight", edge_sign="sign"; scglue 0.4.1's fit() has no such
    # parameters (TypeError) and GraphDataset.graph2triplet always reads the "weight"/"sign" attributes.
    fit_common = dict(neg_samples=10, val_split=0.1, data_batch_size=128)
    if smoke.get("max_epochs"):
        fit_common["max_epochs"] = smoke["max_epochs"]
    balance_kws = dict(resolution=1.0, cutoff=0.5, power=4.0)
    if cfg.get("balance_kws"):  # test-only override; real runs use the canonical values
        balance_kws.update(cfg["balance_kws"])
    adatas = {"rna": rna_tr, "atac": atac_tr}
    vertices = sorted(graph.nodes)
    pre_dir, ft_dir = out / "train" / "pretrain", out / "train" / "fine-tune"
    rec.t0 = time.time()
    t_fit = time.time()

    pretrain = scglue.models.SCGLUEModel(adatas, vertices, **init_kws)
    pretrain.compile(**compile_kws)
    pretrain.fit(adatas, graph, **fit_common, align_burnin=np.inf, safe_burnin=False,
                 directory=pre_dir)
    pretrain.save(pre_dir / "final.dill")

    rna_tr.obsm["X_glue"] = pretrain.encode_data("rna", rna_tr)
    atac_tr.obsm["X_glue"] = pretrain.encode_data("atac", atac_tr)
    scglue.data.estimate_balancing_weight(rna_tr, atac_tr, use_rep="X_glue", **balance_kws)
    scglue.models.configure_dataset(rna_tr, "NB", use_highly_variable=True, use_rep="X_pca",
                                    use_dsc_weight="balancing_weight")
    scglue.models.configure_dataset(atac_tr, "NB", use_highly_variable=True, use_rep="X_lsi",
                                    use_dsc_weight="balancing_weight")

    model = scglue.models.SCGLUEModel(adatas, vertices, **init_kws)
    model.adopt_pretrained_model(scglue.models.load_model(pre_dir / "final.dill"))
    model.compile(**compile_kws)
    model.fit(adatas, graph, **fit_common, directory=ft_dir)
    fit_seconds = time.time() - t_fit
    model.save(ft_dir / "final.dill")
    tr = model.trainer
    receipt["resolved_args"] = dict(
        procedure="run_GLUE.py two-stage (pretrain -> balancing -> new model + adopt_pretrained_model -> fine-tune)",
        init_kws=init_kws, compile_kws=compile_kws,
        trainer=dict(lam_data=tr.lam_data, lam_kl=tr.lam_kl, lam_graph=tr.lam_graph, lam_align=tr.lam_align,
                     lam_sup=tr.lam_sup, dsc_steps=tr.dsc_steps, lr=tr.lr, optim=type(tr.vae_optim).__name__,
                     graph_nll_weight=tr.graph_nll_weight, message_passing=model.net.g2v.message_passing),
        pretrain_fit=dict(fit_common, align_burnin="inf", safe_burnin=False),
        finetune_fit=dict(fit_common),
        auto_resolved=auto.settings, balance_kws=balance_kws,
        random_seed=dict(pretrain=pretrain.random_seed, finetune=model.random_seed),
        dataset_config={k: {kk: (str(vv) if kk == "features" else vv)
                            for kk, vv in a.uns["__scglue__"].items()
                            if kk in ("prob_model", "use_highly_variable", "use_rep", "rep_dim",
                                      "use_dsc_weight", "use_obs_names", "use_cell_type", "use_batch")}
                        for k, a in adatas.items()},
    )
    epochs = pd.DataFrame(rec.rows)
    epochs.to_csv(out / "epochs.csv", index=False)
    bw = {k: a.obs["balancing_weight"].to_numpy() for k, a in (("rna", rna_tr), ("atac", atac_tr))}
    receipt["balancing_weight"] = {k: dict(min=float(np.nanmin(w)) if np.isfinite(w).any() else None,
                                           max=float(np.nanmax(w)) if np.isfinite(w).any() else None,
                                           n_nonfinite=int((~np.isfinite(w)).sum())) for k, w in bw.items()}
    stages_seen = set(epochs.stage) if len(epochs) else set()

    def fail(reason):
        receipt.update(status="failed", failure=reason, epochs_run=int(len(epochs)),
                       end=datetime.datetime.now().isoformat(timespec="seconds"),
                       early_stopping_messages=cap.messages)
        (out / "receipt.json").write_text(json.dumps(receipt, indent=2, default=str))
        raise RuntimeError(reason)

    if any(receipt["balancing_weight"][k]["n_nonfinite"] for k in bw):
        fail("non-finite balancing weights (upstream estimate_balancing_weight)")
    if stages_seen != {"pretrain", "fine-tune"}:
        fail(f"incomplete stages {sorted(stages_seen)} (likely TerminateOnNan)")

    # ---------------------------------------------------------------- evaluation (validation cells)
    val_idx = np.flatnonzero(part == "validation")
    rna_va = rna[val_idx].copy()
    atac_va = atac[val_idx].copy()
    assert (rna_va.obs_names == atac_va.obs_names).all()
    z_rna = model.encode_data("rna", rna_va)
    z_atac = model.encode_data("atac", atac_va)
    if not (np.isfinite(z_rna).all() and np.isfinite(z_atac).all()):
        fail("non-finite validation latents")
    metrics = integration_metrics(z_rna, z_atac, rna_va.obsm["X_pca"], atac_va.obsm["X_lsi"],
                                  rna_va.obs["cell_type"].to_numpy())
    v = pd.DataFrame(model.encode_graph(graph), index=model.vertices)
    metrics.update(graph_probe_metrics(v, probe))
    np.savez_compressed(out / "latents_val.npz", rna=z_rna, atac=z_atac,
                        cell_id=rna_va.obs_names.to_numpy().astype(str))
    np.save(out / "feature_embedding.npy", v.to_numpy())

    stage_summary = {}
    for s, g in epochs.groupby("stage", sort=False):
        stage_summary[s] = dict(epochs_run=int(g.epoch.max()), final_lr=float(g.lr.iloc[-1]),
                                best_val_vae_loss_epoch=int(g.loc[g.val_vae_loss.idxmin(), "epoch"]))
    # scglue logs "Restoring checkpoint" more than once per stage (COMPLETED and TERMINATE handlers), so the
    # restored epoch is read from each stage's own directory (EarlyStopping restores the latest checkpoint).
    for s in ("pretrain", "fine-tune"):
        stage_summary.setdefault(s, {})["restored_checkpoint_epoch"] = restored_epoch(out / "train" / s)
    metrics_out = dict(run_id=cfg["run_id"], dataset=cfg["dataset"], setting=cfg["setting"],
                       condition=cfg["condition"], seed=cfg["seed"], **metrics)
    (out / "metrics.json").write_text(json.dumps(metrics_out, indent=2))

    receipt.update(
        status="completed",
        end=datetime.datetime.now().isoformat(timespec="seconds"),
        fit_seconds=round(fit_seconds, 1),
        device=str(model.net.device),
        n_train_cells=dict(rna=int(rna_tr.n_obs), atac=int(atac_tr.n_obs)),
        n_val_cells=int(val_idx.size),
        stages=stage_summary,
        epochs_run=int(len(epochs)),
        early_stopping_epoch=stage_summary.get("fine-tune", {}).get("restored_checkpoint_epoch"),
        early_stopping_messages=cap.messages,
        validation_metrics=metrics,
        artifacts={p.name: str(p) for p in sorted(out.iterdir())},
    )
    (out / "receipt.json").write_text(json.dumps(receipt, indent=2, default=str))
    print(json.dumps(metrics_out, indent=1))


if __name__ == "__main__":
    main()
