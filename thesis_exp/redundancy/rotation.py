r"""
Step 8 (optional): orthogonal rotation symmetry of the latent space.

For a random orthogonal Q (50x50, seed 0) we rotate the cell-embedding means
``u`` and feature-embedding means ``v`` and evaluate, on fixed training
minibatches (eval mode, no sampling):

* data NLL per modality and graph NLL at the means   (expected: unchanged)
* KL with rotated means and the *original* diagonal stds (exactly unchanged,
  since |mu Q| = |mu|)
* KL with the rotated covariance projected back to the diagonal family,
  sigma'^2 = diag(Q^T diag(sigma^2) Q)   (expected: small, nonzero change)

Usage: python -m thesis_exp.redundancy.rotation --config CFG
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.distributions as D
from scipy.stats import ortho_group

import scglue

from . import core


def kl_diag(mu, sd):
    return D.kl_divergence(D.Normal(mu, sd), D.Normal(torch.zeros_like(mu), torch.ones_like(sd))).sum(1)


def rotate_diag_sd(sd, Q):
    # diag(Q^T diag(s^2) Q)_j = sum_i Q_ij^2 s_i^2
    return torch.sqrt((sd ** 2) @ (Q ** 2))


def terms(net, tr, data, U, V, Usd, Vsd):
    x, xrep, xbch, xlbl, xdwt, xflag, eidx, ewt, esgn = data
    out = {}
    g_nll = -net.v2g(V, eidx, esgn).log_prob(ewt)
    pos = ewt != 0
    out["g_nll_at_mean"] = float(0.5 * (g_nll[pos].mean() + g_nll[~pos].mean()))
    out["g_kl"] = float(kl_diag(V, Vsd).mean() / V.shape[0])
    for k in net.keys:
        u, l = U[k]
        vk = V[getattr(net, f"{k}_idx")]
        out[f"x_{k}_nll_at_mean"] = float(-net.u2x[k](u, vk, xbch[k], l).log_prob(x[k]).nanmean())
        out[f"x_{k}_kl"] = float(kl_diag(u, Usd[k]).mean() / x[k].shape[1])
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    a = p.parse_args()
    cfg = core.load_config(a.config)
    rc = cfg["rotation"]
    out = Path(cfg["out_root"]) / cfg["run_name"]
    out.mkdir(parents=True, exist_ok=True)
    start = core.now()
    core.save_resolved_config(cfg, out)
    torch.set_num_threads(int(cfg.get("threads", 4)))
    graph = core.load_graph(cfg)
    adatas = core.load_adatas(cfg, partition="train", limit=rc.get("limit_cells"))
    core.attach_balancing(adatas, cfg["checkpoint"])
    core.configure(adatas)
    model = core.load_checkpoint(cfg["checkpoint"])
    model.net.cpu().double()
    trip = core.graph_triplet(model, graph)
    core.set_trainer_graph(model, trip, dtype=torch.float64)
    net, tr = model.net, model.trainer
    net.eval()
    d = net.g2v.vrepr.shape[1]
    Q = torch.as_tensor(ortho_group.rvs(d, random_state=0))
    batches = core.fixed_batches(model, adatas, graph, rc["n_batches"], seed=rc["batch_seed"])
    rows = []
    with torch.no_grad():
        v = net.g2v(tr.eidx, tr.enorm, tr.esgn)
        for i, b in enumerate(batches):
            data = tr.format_data(core.cast_batch(b, torch.float64))
            x, xrep = data[0], data[1]
            U, Usd = {}, {}
            for k in net.keys:
                uk, lk = net.x2u[k](x[k], xrep[k], lazy_normalizer=False)
                U[k], Usd[k] = (uk.mean, lk), uk.stddev
            base = terms(net, tr, data, U, v.mean, Usd, v.stddev)
            Ur = {k: (U[k][0] @ Q, U[k][1]) for k in net.keys}
            rot_keep = terms(net, tr, data, Ur, v.mean @ Q, Usd, v.stddev)
            Usd_r = {k: rotate_diag_sd(Usd[k], Q) for k in net.keys}
            rot_diag = terms(net, tr, data, Ur, v.mean @ Q, Usd_r, rotate_diag_sd(v.stddev, Q))
            for name, r in (("original", base), ("rotated_keep_sd", rot_keep),
                            ("rotated_diag_projected_sd", rot_diag)):
                rows.append(dict(batch=i, variant=name, **r))
    df = pd.DataFrame(rows)
    df.to_csv(out / "rotation_per_batch.csv", index=False)
    ref = df[df.variant == "original"].set_index("batch")
    summ = {}
    for name in ("rotated_keep_sd", "rotated_diag_projected_sd"):
        cur = df[df.variant == name].set_index("batch")
        cols = [c for c in ref.columns if c != "variant"]
        dd = (cur[cols] - ref[cols])
        summ[name] = {c: dict(max_abs_diff=float(dd[c].abs().max()),
                              max_rel_diff=float((dd[c].abs() / ref[c].abs()).max()),
                              mean_diff=float(dd[c].mean())) for c in cols}
    summ["orthogonality_error"] = float((Q.T @ Q - torch.eye(d, dtype=Q.dtype)).abs().max())
    (out / "rotation_summary.json").write_text(json.dumps(summ, indent=2))
    print(json.dumps(summ, indent=2))
    core.write_receipt(out, cfg, start, summary=summ, checkpoint=cfg["checkpoint"],
                       artifacts=dict(per_batch=str(out / "rotation_per_batch.csv")))


if __name__ == "__main__":
    main()
