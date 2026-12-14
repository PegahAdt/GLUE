r"""
Step 6 (optional): same function, different training path.

From the checkpoint, continue training with fresh optimizers (default
``compile``) for two parameterizations of the *same* function:

  A: (A_0, R)                     -- upstream GCN encoder
  B: (I, A_0 R)                   -- message_passing=False

Both see identical minibatches, graph samples, dropout masks and noise
(``torch.manual_seed`` per step). We track the divergence of ``loc``.

Usage: python -m thesis_exp.redundancy.dynamics --config CFG
"""

import argparse
import json
import types
from math import ceil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

import scglue

from . import core


def loc_of(model):
    tr = model.trainer
    model.net.eval()
    with torch.no_grad():
        return model.net.g2v(tr.eidx, tr.enorm, tr.esgn).loc.double().cpu().numpy()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    a = p.parse_args()
    cfg = core.load_config(a.config)
    dc = cfg["dynamics"]
    out = Path(cfg["out_root"]) / cfg["run_name"]
    out.mkdir(parents=True, exist_ok=True)
    start = core.now()
    core.save_resolved_config(cfg, out)
    torch.set_num_threads(int(cfg.get("threads", 4)))
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    graph = core.load_graph(cfg)
    adatas = core.load_adatas(cfg, partition="train", limit=dc.get("limit_cells"))
    core.attach_balancing(adatas, cfg["checkpoint"])
    core.configure(adatas)

    models = {}
    for name in ("A_gcn", "B_no_mp"):
        m = scglue.models.load_model(cfg["checkpoint"])
        m.net.to(dev)
        trip = core.graph_triplet(m, graph)
        if name == "B_no_mp":
            R = m.net.g2v.vrepr.detach().double().cpu().numpy()
            with torch.no_grad():
                m.net.g2v.vrepr.copy_(torch.as_tensor(core.propagation_matrix(trip) @ R,
                                                      dtype=torch.float32, device=dev))
            m.net.g2v.message_passing = False
        m.compile()  # fresh optimizers, default hyperparameters
        core.set_trainer_graph(m, trip)
        models[name] = m
    loc0 = loc_of(models["A_gcn"])
    scale = np.abs(loc0).max()
    steps_per_epoch = ceil(adatas["rna"].n_obs / 128)
    n_steps = dc["epochs"] * steps_per_epoch
    rows = []

    def record(step):
        la, lb = loc_of(models["A_gcn"]), loc_of(models["B_no_mp"])
        rows.append(dict(step=step, loc_div_rel=float(np.abs(la - lb).max() / scale),
                         loc_div_rms=float(np.sqrt(((la - lb) ** 2).mean())),
                         A_move_rel=float(np.abs(la - loc0).max() / scale),
                         B_move_rel=float(np.abs(lb - loc0).max() / scale)))
    record(0)
    for step, b in enumerate(core.iter_batches(models["A_gcn"], adatas, graph, n_steps,
                                               seed=dc["batch_seed"]), start=1):
        engine = types.SimpleNamespace(state=types.SimpleNamespace(epoch=1 + (step - 1) // steps_per_epoch))
        rows_loss = {}
        for name, m in models.items():
            torch.manual_seed(dc["noise_seed"] + step)
            losses = m.trainer.train_step(engine, b)
            rows_loss.update({f"{name}_{k}": float(losses[k]) for k in ("vae_loss", "g_nll")})
        if step % dc["record_every"] == 0 or step == n_steps:
            record(step)
            rows[-1].update(rows_loss)
            print(rows[-1], flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "dynamics.csv", index=False)
    fig, ax = plt.subplots(figsize=(5, 3.2))
    ax.plot(df.step, df.loc_div_rel, label="|loc_A - loc_B| (max, rel.)")
    ax.plot(df.step, df.A_move_rel, label="A moved from checkpoint", ls="--")
    ax.plot(df.step, df.B_move_rel, label="B moved from checkpoint", ls=":")
    ax.set_xlabel("optimizer step")
    ax.set_ylabel("relative to max|loc_0|")
    ax.set_yscale("symlog", linthresh=1e-7)
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "dynamics_loc_divergence.png", dpi=150)
    core.write_receipt(out, cfg, start, steps=n_steps, device=str(dev),
                       final=rows[-1], checkpoint=cfg["checkpoint"],
                       artifacts=dict(csv=str(out / "dynamics.csv"),
                                      figure=str(out / "dynamics_loc_divergence.png")))


if __name__ == "__main__":
    main()
