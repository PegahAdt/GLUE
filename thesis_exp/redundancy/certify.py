r"""
Steps 3-5: build A_0 exactly, check invertibility of every A_{g'}, and certify
that (a) no-message-passing with R' = A_0 R and (b) gated encoders with
R' = A_{g'}^{-1} A_0 R reproduce the checkpoint's loc / std / losses.

Usage: python -m thesis_exp.redundancy.certify --config CFG
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import scipy.sparse.csgraph as csgraph
import scipy.sparse.linalg as spla
import torch

import scglue

from . import core


# ------------------------------------------------------------------ gates


def make_gates(trip, n_batches_seed: int = 0) -> dict:
    s, t = trip["eidx"]
    n = s.size
    rid = core.relationship_ids(trip)
    n_rel = rid.max() + 1
    gates = {
        "all_0.5": np.full(n, 0.5),
        "uniform_0.05_1_seed0": np.random.default_rng(0).uniform(0.05, 1.0, n),
    }
    drop = np.zeros(n_rel, dtype=bool)
    drop[np.random.default_rng(0).choice(n_rel, int(round(0.1 * n_rel)), replace=False)] = True
    g = np.ones(n)
    g[(rid >= 0) & drop[np.maximum(rid, 0)]] = 0.0
    gates["drop10pct_relationships_seed0"] = g
    gates["all_0_selfloops_only"] = np.zeros(n)
    for v in gates.values():
        v[s == t] = 1.0  # cosmetic: self-loops are forced to 1 anyway
    return gates


# ---------------------------------------------------------- invertibility


def components(trip) -> np.ndarray:
    s, t = trip["eidx"]
    n = int(trip["eidx"].max()) + 1
    m = s != t
    adj = sp.coo_matrix((np.ones(m.sum()), (s[m], t[m])), shape=(n, n)).tocsr()
    return csgraph.connected_components(adj, directed=False)[1]


def blocks(A: sp.spmatrix, lab: np.ndarray):
    r"""A is block diagonal over connected components (self-loops + graph edges only)."""
    A = A.tocsr()
    order = np.argsort(lab, kind="stable")
    bounds = np.flatnonzero(np.diff(lab[order])) + 1
    for idx in np.split(order, bounds):
        yield idx, A[idx][:, idx].toarray()


def invertibility(A: sp.csc_matrix, lab: np.ndarray, rtol: float = 1e-12) -> tuple:
    out = dict(n=A.shape[0], nnz=A.nnz)
    # exact per-component spectrum (components have <= a few hundred vertices)
    nullity, smin, cond2, n_sing_vertices = 0, np.inf, 0.0, 0
    for idx, blk in blocks(A, lab):
        sv = np.linalg.svd(blk, compute_uv=False)
        k = int((sv <= rtol * max(sv.max(), 1.0)).sum())
        nullity += k
        n_sing_vertices += idx.size if k else 0
        smin = min(smin, sv.min())
        if not k:
            cond2 = max(cond2, sv.max() / sv.min())
    out.update(nullity=nullity, min_singular_value=float(smin),
               max_cond2_nonsingular_component=float(cond2),
               n_vertices_in_singular_components=n_sing_vertices)
    try:
        lu = spla.splu(A.tocsc())
    except RuntimeError as e:  # "Factor is exactly singular"
        out.update(splu_ok=False, error=str(e), finite=False)
        return out, None
    udiag = np.abs(lu.U.diagonal())
    inv = spla.LinearOperator(A.shape, matvec=lu.solve, rmatvec=lambda x: lu.solve(x, trans="T"),
                              dtype=np.float64)
    norm_a = spla.onenormest(A)
    norm_inv = spla.onenormest(inv)
    out.update(splu_ok=True, min_abs_diag_U=float(udiag.min()), max_abs_diag_U=float(udiag.max()),
               onenorm_A=float(norm_a), onenorm_Ainv=float(norm_inv),
               cond1_est=float(norm_a * norm_inv), finite=bool(np.isfinite(norm_a * norm_inv)))
    return out, lu


def component_lstsq(A: sp.spmatrix, B: np.ndarray, lab: np.ndarray):
    r"""Minimum-norm least-squares solve per component; returns X and per-row residual."""
    X = np.zeros_like(B)
    for idx, blk in blocks(A, lab):
        X[idx] = np.linalg.lstsq(blk, B[idx], rcond=None)[0]
    resid = np.abs(A @ X - B).max(axis=1)
    return X, resid


def graph_structure(trip, lab: np.ndarray, is_gene: np.ndarray) -> dict:
    s, t = trip["eidx"]
    n = lab.size
    m = s != t
    adj = sp.coo_matrix((np.ones(m.sum()), (s[m], t[m])), shape=(n, n)).tocsr()
    sizes = np.bincount(lab)
    deg = np.asarray((adj != 0).sum(axis=1)).ravel()
    desc = lambda d: dict(min=int(d.min()), median=float(np.median(d)), mean=float(d.mean()),
                          max=int(d.max()), n_zero=int((d == 0).sum()),
                          hist={int(k): int(v) for k, v in zip(*np.unique(np.minimum(d, 20), return_counts=True))})
    return dict(n_components=int(sizes.size), component_size_hist={
        int(k): int(v) for k, v in zip(*np.unique(np.minimum(sizes, 50), return_counts=True))},
        largest_component=int(sizes.max()), n_isolated=int((sizes == 1).sum()),
        n_two_vertex_components=int((sizes == 2).sum()),
        degree_genes=desc(deg[is_gene]), degree_peaks=desc(deg[~is_gene]),
        weights_unique=np.unique(trip["ewt"]).tolist()[:10], signs_unique=np.unique(trip["esgn"]).tolist())


def isolated_pair_check(trip, lab, loc, std) -> dict:
    r"""In a 1-gene/1-peak component with unit weights, A_0 forces H_gene == H_peak."""
    sizes = np.bincount(lab)
    pairs = [np.flatnonzero(lab == c) for c in np.flatnonzero(sizes == 2)]
    dl = max((np.abs(loc[i] - loc[j]).max() for i, j in pairs), default=np.nan)
    ds = max((np.abs(std[i] - std[j]).max() for i, j in pairs), default=np.nan)
    return dict(n_pairs=len(pairs), max_abs_loc_diff_within_pair=float(dl),
                max_abs_std_diff_within_pair=float(ds), loc_scale=float(np.abs(loc).max()))


# ------------------------------------------------------------- comparison


def encoder_out(model, trip, dtype):
    tr = model.trainer
    core.set_trainer_graph(model, trip, dtype=dtype)
    with torch.no_grad():
        v = model.net.g2v(tr.eidx, tr.enorm, tr.esgn)
    return v.loc.double().cpu().numpy(), v.scale.double().cpu().numpy()


def diff(a, b) -> dict:
    d = np.abs(a - b)
    return dict(max_abs=float(d.max()), rel=float(d.max() / np.abs(b).max()))


def load_variant(cfg, dtype, R=None, message_passing=True, gate=None):
    model = core.load_checkpoint(cfg["checkpoint"])
    model.net.cpu()
    if dtype == torch.float64:
        model.net.double()
    enc = model.net.g2v
    if R is not None:
        with torch.no_grad():
            enc.vrepr.copy_(torch.as_tensor(R, dtype=dtype))
    enc.message_passing = message_passing
    enc.edge_gate = None if gate is None else torch.as_tensor(gate, dtype=dtype)
    return model


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    a = p.parse_args()
    cfg = core.load_config(a.config)
    cc = cfg["certify"]
    out = Path(cfg["out_root"]) / cfg["run_name"]
    out.mkdir(parents=True, exist_ok=True)
    start = core.now()
    core.save_resolved_config(cfg, out)
    torch.set_num_threads(int(cfg.get("threads", 4)))

    graph = core.load_graph(cfg)
    adatas = core.load_adatas(cfg, partition="train", limit=cc.get("limit_cells"))
    core.attach_balancing(adatas, cfg["checkpoint"])
    core.configure(adatas)
    base32 = load_variant(cfg, torch.float32)
    trip = core.graph_triplet(base32, graph)
    rna_vars = set(adatas["rna"].var_names)
    is_gene = np.array([v in rna_vars for v in base32.vertices])
    lab = components(trip)
    batches = core.fixed_batches(base32, adatas, graph, cc["n_batches"], seed=cc["batch_seed"])
    R32 = base32.net.g2v.vrepr.detach().numpy().copy()
    R = R32.astype(np.float64)

    # ---- step 3: A_0 exactly as GraphConv applies it
    A0 = core.propagation_matrix(trip)
    tr = base32.trainer
    core.set_trainer_graph(base32, trip)
    with torch.no_grad():
        conv32 = base32.net.g2v.conv(base32.net.g2v.vrepr, tr.eidx, tr.enorm, tr.esgn).numpy()
    A0_32 = A0.astype(np.float32)
    step3 = dict(
        float32_rel=float(np.abs(A0_32 @ R32 - conv32).max() / np.abs(conv32).max()),
    )
    e64 = torch.as_tensor(trip["enorm"], dtype=torch.float64)
    s64 = torch.as_tensor(trip["esgn"], dtype=torch.float64)
    conv64 = base32.net.g2v.conv(torch.as_tensor(R), tr.eidx, e64, s64).numpy()
    step3["float64_rel"] = float(np.abs(A0 @ R - conv64).max() / np.abs(conv64).max())
    step3["pass"] = step3["float32_rel"] < 1e-6 and step3["float64_rel"] < 1e-13
    print("step3", step3, flush=True)

    # ---- step 4: invertibility
    gates = make_gates(trip)
    inv_rows, lus = [], {}
    for name, g in [("A_0", None), *gates.items()]:
        A = A0 if g is None else core.propagation_matrix(trip, g)
        info, lu = invertibility(A, lab)
        inv_rows.append(dict(matrix=name, **info))
        lus[name] = (A, lu)
        print("step4", inv_rows[-1], flush=True)
    structure = graph_structure(trip, lab, is_gene)
    l0, s0 = encoder_out(base32, trip, torch.float32)
    structure["checkpoint_isolated_pairs"] = isolated_pair_check(trip, lab, l0, s0)
    print("isolated pairs", structure["checkpoint_isolated_pairs"], flush=True)
    pd.DataFrame(inv_rows).to_csv(out / "invertibility.csv", index=False)
    (out / "graph_structure.json").write_text(json.dumps(structure, indent=2))

    # ---- step 5: certificates
    A0R = A0 @ R
    cases = {"a_no_message_passing": dict(R=A0R, message_passing=False, gate=None, cond=None,
                                          solver="none (R'=A_0 R)", resid_max=0.0, n_rows_resid=0)}
    for name, g in gates.items():
        A, lu = lus[name]
        info = next(r for r in inv_rows if r["matrix"] == name)
        if lu is not None:
            X, solver = lu.solve(A0R), "splu"
            resid = np.abs(A @ X - A0R).max(axis=1)
        else:  # singular A_{g'}: best representable R' (min-norm least squares per component)
            X, resid = component_lstsq(A, A0R, lab)
            solver = "component_lstsq (A_g' singular)"
        scale = np.abs(A0R).max()
        cases[f"b_{name}"] = dict(R=X, message_passing=True, gate=g, cond=info.get("cond1_est"),
                                  solver=solver, resid_max=float(resid.max() / scale),
                                  n_rows_resid=int((resid > 1e-10 * scale).sum()))
    rows, loss_tables = [], []
    for dtype, tag in ((torch.float32, "float32"), (torch.float64, "float64")):
        ref = load_variant(cfg, dtype)
        ref_loc, ref_std = encoder_out(ref, trip, dtype)
        ref_loss = core.batch_losses(ref, batches, cc["noise_seed"], dtype=dtype)
        ref_loss.insert(0, "batch", range(len(ref_loss)))
        loss_tables.append(ref_loss.assign(case="original", precision=tag))
        for name, case in cases.items():
            if case is None:
                rows.append(dict(case=name, precision=tag, skipped="A_g singular"))
                continue
            m = load_variant(cfg, dtype, R=case["R"], message_passing=case["message_passing"],
                             gate=case["gate"])
            loc, std = encoder_out(m, trip, dtype)
            ls = core.batch_losses(m, batches, cc["noise_seed"], dtype=dtype)
            ls.insert(0, "batch", range(len(ls)))
            loss_tables.append(ls.assign(case=name, precision=tag))
            d = (ls[list(core.LOSS_KEYS)] - ref_loss[list(core.LOSS_KEYS)]).abs()
            rel = d / ref_loss[list(core.LOSS_KEYS)].abs()
            dl, ds = diff(loc, ref_loc), diff(std, ref_std)
            tol = 1e-5 if tag == "float32" else 1e-10
            row = dict(case=name, precision=tag, loc_max_abs=dl["max_abs"], loc_rel=dl["rel"],
                       std_max_abs=ds["max_abs"], std_rel=ds["rel"],
                       R_frob_ratio=float(np.linalg.norm(case["R"]) / np.linalg.norm(R)),
                       cond1_est=case["cond"], solver=case["solver"],
                       H_residual_rel=case["resid_max"], n_vertices_H_unreachable=case["n_rows_resid"],
                       **{f"maxabs_d_{k}": float(d[k].max()) for k in core.LOSS_KEYS},
                       **{f"maxrel_d_{k}": float(rel[k].max()) for k in core.LOSS_KEYS},
                       pass_locstd=bool(dl["rel"] <= tol and ds["rel"] <= tol))
            rows.append(row)
            print("step5", {k: row[k] for k in ("case", "precision", "loc_rel", "std_rel",
                                                  "maxrel_d_vae_loss", "R_frob_ratio")}, flush=True)
            del m
    cert = pd.DataFrame(rows)
    cert.to_csv(out / "certificates.csv", index=False)
    pd.concat(loss_tables).to_csv(out / "certificate_losses_per_batch.csv", index=False)
    (out / "step3.json").write_text(json.dumps(step3, indent=2))
    core.write_receipt(out, cfg, start, step3=step3, n_batches=len(batches),
                       checkpoint=cfg["checkpoint"],
                       checkpoint_sha256=core.sha256_file(cfg["checkpoint"]),
                       artifacts=dict(certificates=str(out / "certificates.csv"),
                                      invertibility=str(out / "invertibility.csv"),
                                      structure=str(out / "graph_structure.json"),
                                      losses=str(out / "certificate_losses_per_batch.csv")))


if __name__ == "__main__":
    main()
