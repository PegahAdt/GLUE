r"""
Step 7: gate-gradient stationarity at the checkpoint.

An all-ones gate tensor (gate *value*, not a logit) is attached to the graph
encoder. For K independent draws (minibatch, graph sample, reparameterization
noise; eval mode; no optimizer steps) we record per-directed-edge gradients of

  (i)  the full objective  ``vae_loss``  (``gen_loss`` differs only by the
       discriminator term, which does not depend on the gates), and
  (ii) the data-only term  ``lam_data * sum_k w_k * x_k_nll``.

Usage: python -m thesis_exp.redundancy.stationarity --config CFG
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import scglue

from . import core


def snr_stats(G: np.ndarray) -> pd.DataFrame:
    K = G.shape[0]
    mean = G.mean(0)
    sd = G.std(0, ddof=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        snr = np.abs(mean) / (sd / np.sqrt(K))
    return pd.DataFrame(dict(mean=mean, sd=sd, snr=snr))


def summarize(G: np.ndarray, n_null: int, seed: int) -> dict:
    st = snr_stats(G)
    rng = np.random.default_rng(seed)
    null_med, null_frac = [], []
    for _ in range(n_null):
        flip = rng.choice([-1.0, 1.0], size=(G.shape[0], 1))
        ns = snr_stats(G * flip)
        null_med.append(float(np.nanmedian(ns.snr)))
        null_frac.append(float((ns.snr > 3).mean()))
    return dict(n=int(G.shape[1]), K=int(G.shape[0]),
                median_snr=float(np.nanmedian(st.snr)), frac_snr_gt3=float((st.snr > 3).mean()),
                null_median_snr=float(np.mean(null_med)), null_median_snr_sd=float(np.std(null_med)),
                null_frac_snr_gt3=float(np.mean(null_frac)), null_frac_snr_gt3_sd=float(np.std(null_frac)),
                mean_abs_mean=float(np.abs(st["mean"]).mean()), mean_sd=float(st.sd.mean()),
                rms_mean=float(np.sqrt((st["mean"] ** 2).mean()))), st


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    a = p.parse_args()
    cfg = core.load_config(a.config)
    sc = cfg["stationarity"]
    out = Path(cfg["out_root"]) / cfg["run_name"]
    out.mkdir(parents=True, exist_ok=True)
    start = core.now()
    core.save_resolved_config(cfg, out)
    torch.set_num_threads(int(cfg.get("threads", 4)))
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    graph = core.load_graph(cfg)
    adatas = core.load_adatas(cfg, partition="train", limit=sc.get("limit_cells"))
    core.attach_balancing(adatas, cfg["checkpoint"])
    core.configure(adatas)
    model = core.load_checkpoint(cfg["checkpoint"])
    model.net.to(dev)
    trip = core.graph_triplet(model, graph)
    core.set_trainer_graph(model, trip)
    tr = model.trainer
    s, t = trip["eidx"]
    nonself = s != t
    gate = torch.ones(s.size, device=dev, requires_grad=True)
    model.net.g2v.edge_gate = gate
    for prm in model.net.parameters():
        prm.requires_grad_(False)  # only gate (and optionally vrepr) gradients are needed
    vrepr = model.net.g2v.vrepr
    r_grad = bool(sc.get("r_grad", False))
    vrepr.requires_grad_(r_grad)
    mode = sc.get("mode", "eval")  # "eval": no dropout, BN running stats; "train": training objective
    model.net.train(mode == "train")
    K = sc["K"]
    Gf = np.empty((K, nonself.sum()), dtype=np.float64)
    Gd = np.empty_like(Gf)
    S1 = torch.zeros_like(vrepr, dtype=torch.float64)
    S2 = torch.zeros_like(S1)
    n = 0
    for i, b in enumerate(core.iter_batches(model, adatas, graph, K, seed=sc["batch_seed"])):
        torch.manual_seed(sc["noise_seed"] + i)
        L = tr.compute_losses(tr.format_data(b), epoch=1)
        data_only = tr.lam_data * sum(tr.modality_weight[k] * L[f"x_{k}_nll"] for k in model.net.keys)
        if r_grad:
            gf, gr = torch.autograd.grad(L["vae_loss"], [gate, vrepr], retain_graph=True)
            S1 += gr.double()
            S2 += gr.double() ** 2
        else:
            gf, = torch.autograd.grad(L["vae_loss"], gate, retain_graph=True)
        gd, = torch.autograd.grad(data_only, gate)
        Gf[i] = gf.double().cpu().numpy()[nonself]
        Gd[i] = gd.double().cpu().numpy()[nonself]
        n += 1
        if i % 100 == 0:
            print(f"draw {i}", flush=True)
    Gf, Gd = Gf[:n], Gd[:n]
    if K <= 500:
        np.savez_compressed(out / "gate_gradients.npz", full=Gf.astype(np.float32),
                            data=Gd.astype(np.float32), eidx=trip["eidx"][:, nonself])
    r_stats = None
    if r_grad:
        mean = (S1 / n).cpu().numpy()
        sd = np.sqrt(np.maximum((S2 / n).cpu().numpy() - mean ** 2, 0) * n / (n - 1))
        with np.errstate(divide="ignore", invalid="ignore"):
            snr = np.abs(mean) / (sd / np.sqrt(n))
        r_stats = dict(median_snr=float(np.nanmedian(snr)), frac_snr_gt3=float(np.nanmean(snr > 3)),
                       mean_norm_over_draw_sd_norm=float(np.linalg.norm(mean) / np.linalg.norm(sd)),
                       mean_norm=float(np.linalg.norm(mean)), note="elementwise over vrepr (vertices x dims), full objective")
        print("R-gradient", r_stats, flush=True)

    rid = core.relationship_ids(trip)[nonself]
    n_rel = rid.max() + 1
    def per_rel(G):
        R = np.zeros((G.shape[0], n_rel))
        np.add.at(R.T, rid, G.T)
        return R
    # relationships in 2-vertex components (isolated gene-peak pairs) span null(A_0^T)
    from .certify import components
    lab = components(trip)
    sizes = np.bincount(lab)
    pair_rel = np.zeros(n_rel, dtype=bool)
    pair_rel[rid[sizes[lab[s[nonself]]] == 2]] = True
    pair_dir = pair_rel[rid]
    summary = {"n_isolated_pair_relationships": int(pair_rel.sum()), "mode": mode, "K_used": n}
    if r_stats is not None:
        summary["vrepr_gradient_full"] = r_stats
    stats = {}
    for name, G in (("full", Gf), ("data_only", Gd)):
        summary[f"{name}/directed"], stats[(name, "directed")] = summarize(G, sc["n_null"], 0)
        Gr = per_rel(G)
        summary[f"{name}/relationship"], stats[(name, "rel")] = summarize(Gr, sc["n_null"], 0)
        summary[f"{name}/relationship_excl_isolated_pairs"], _ = summarize(Gr[:, ~pair_rel], sc["n_null"], 0)
        if pair_rel.any():
            summary[f"{name}/relationship_isolated_pairs_only"], _ = summarize(Gr[:, pair_rel], sc["n_null"], 0)
    (out / "stationarity_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))

    # tension score: per-relationship mean data-only gradient
    verts = np.asarray(model.vertices)
    genes = set(adatas["rna"].var_names)
    ss, tt = s[nonself], t[nonself]
    first = pd.Series(np.arange(rid.size)).groupby(rid).first().to_numpy()
    u, v = verts[ss[first]], verts[tt[first]]
    is_gene_u = np.array([x in genes for x in u])
    st = stats[("data_only", "rel")]
    tension = pd.DataFrame(dict(gene=np.where(is_gene_u, u, v), peak=np.where(is_gene_u, v, u),
                                mean=st["mean"].to_numpy(), sd=st["sd"].to_numpy(), SNR=st.snr.to_numpy()))
    stf = stats[("full", "rel")]
    tension["full_mean"] = stf["mean"].to_numpy()
    tension["full_SNR"] = stf.snr.to_numpy()
    tension["isolated_pair"] = pair_rel
    tension.to_parquet(out / "tension_score.parquet", index=False)
    # histogram-friendly small CSV of SNR quantiles
    q = np.linspace(0, 1, 101)
    pd.DataFrame({f"{n}_{lvl}": np.nanquantile(stats[(n, lvl)].snr, q)
                  for n in ("full", "data_only") for lvl in ("directed", "rel")},
                 index=q).to_csv(out / "snr_quantiles.csv", index_label="q")
    core.write_receipt(out, cfg, start, K=n, summary=summary, device=str(dev),
                       checkpoint=cfg["checkpoint"],
                       artifacts=dict(gradients=str(out / "gate_gradients.npz"),
                                      tension=str(out / "tension_score.parquet"),
                                      summary=str(out / "stationarity_summary.json")))


if __name__ == "__main__":
    main()
