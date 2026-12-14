r"""
Defaults of the new GraphEncoder flags reproduce upstream exactly, and the
reparameterization algebra holds on a small synthetic problem.
"""

import types

import anndata as ad
import networkx as nx
import numpy as np
import pandas as pd
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import torch
import torch.distributions as D
import torch.nn.functional as F

import scglue
from scglue.num import EPS

from thesis_exp.redundancy import core


def upstream_forward(self, eidx, enorm, esgn):
    r"""Verbatim copy of scglue 0.4.1 ``sc.GraphEncoder.forward``."""
    ptr = self.conv(self.vrepr, eidx, enorm, esgn)
    loc = self.loc(ptr)
    std = F.softplus(self.std_lin(ptr)) + EPS
    return D.Normal(loc, std)


def make_problem(seed=0, n_cells=60, n_genes=12, n_peaks=30):
    rng = np.random.default_rng(seed)
    genes = [f"g{i}" for i in range(n_genes)]
    peaks = [f"p{i}" for i in range(n_peaks)]
    rna = ad.AnnData(sp.csr_matrix(rng.poisson(2.0, (n_cells, n_genes)).astype(np.float32)),
                     obs=pd.DataFrame(index=[f"r{i}_RNA" for i in range(n_cells)]),
                     var=pd.DataFrame(index=genes))
    atac = ad.AnnData(sp.csr_matrix(rng.poisson(0.5, (n_cells, n_peaks)).astype(np.float32)),
                      obs=pd.DataFrame(index=[f"a{i}_ATAC" for i in range(n_cells)]),
                      var=pd.DataFrame(index=peaks))
    g = nx.MultiDiGraph()
    for v in genes + peaks:
        g.add_edge(v, v, weight=1.0, sign=1)
    for j, p in enumerate(peaks):
        for gi in rng.choice(n_genes, size=1 + j % 2, replace=False):
            w = float(rng.uniform(0.2, 1.0))
            g.add_edge(genes[gi], p, weight=w, sign=1)
            g.add_edge(p, genes[gi], weight=w, sign=1)
    scglue.models.configure_dataset(rna, "NB", use_highly_variable=False)
    scglue.models.configure_dataset(atac, "NB", use_highly_variable=False)
    adatas = {"rna": rna, "atac": atac}
    model = scglue.models.SCGLUEModel(adatas, sorted(g.nodes), latent_dim=8, h_dim=16,
                                      random_seed=0)
    model.compile()
    # non-zero vrepr so the encoder is not trivially zero
    with torch.no_grad():
        model.net.g2v.vrepr.normal_(generator=torch.Generator().manual_seed(1))
    return model, adatas, g


def losses(model, batches, seed=123):
    return core.batch_losses(model, batches, noise_seed=seed)


def test_defaults_match_upstream_loss():
    model, adatas, g = make_problem()
    trip = core.graph_triplet(model, g)
    core.set_trainer_graph(model, trip)
    batches = core.fixed_batches(model, adatas, g, n_batches=3, seed=0, data_batch_size=16)
    enc = model.net.g2v
    assert enc.message_passing is True and enc.edge_gate is None
    new = losses(model, batches)
    enc.forward = types.MethodType(upstream_forward, enc)
    old = losses(model, batches)
    pd.testing.assert_frame_equal(new, old, check_exact=True)


def test_all_ones_gate_is_identity():
    model, adatas, g = make_problem()
    trip = core.graph_triplet(model, g)
    eidx = torch.as_tensor(trip["eidx"])
    enorm = torch.as_tensor(trip["enorm"], dtype=torch.float32)
    esgn = torch.as_tensor(trip["esgn"], dtype=torch.float32)
    enc = model.net.g2v
    ref = enc(eidx, enorm, esgn)
    enc.edge_gate = torch.ones(eidx.shape[1])
    gated = enc(eidx, enorm, esgn)
    assert torch.equal(ref.loc, gated.loc) and torch.equal(ref.scale, gated.scale)


def test_propagation_matrix_matches_conv_and_certificates():
    model, _, g = make_problem()
    trip = core.graph_triplet(model, g)
    enc = model.net.g2v.double()
    eidx = torch.as_tensor(trip["eidx"])
    enorm = torch.as_tensor(trip["enorm"], dtype=torch.float64)
    esgn = torch.as_tensor(trip["esgn"], dtype=torch.float64)
    R = enc.vrepr.detach().numpy().copy()
    A0 = core.propagation_matrix(trip)
    conv = enc.conv(enc.vrepr, eidx, enorm, esgn).detach().numpy()
    np.testing.assert_allclose(A0 @ R, conv, rtol=0, atol=1e-13)
    ref = enc(eidx, enorm, esgn)

    # (a) no message passing with R' = A0 R
    with torch.no_grad():
        enc.vrepr.copy_(torch.as_tensor(A0 @ R))
    enc.message_passing = False
    out = enc(eidx, enorm, esgn)
    np.testing.assert_allclose(out.loc.detach(), ref.loc.detach(), rtol=1e-12, atol=1e-12)
    enc.message_passing = True

    # (b) gate g' with R' = A_{g'}^{-1} A0 R
    gate = np.random.default_rng(0).uniform(0.05, 1.0, trip["eidx"].shape[1])
    Ag = core.propagation_matrix(trip, gate)
    Rg = spla.splu(Ag).solve(A0 @ R)
    with torch.no_grad():
        enc.vrepr.copy_(torch.as_tensor(Rg))
    enc.edge_gate = torch.as_tensor(gate)
    out = enc(eidx, enorm, esgn)
    np.testing.assert_allclose(out.loc.detach(), ref.loc.detach(), rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(out.scale.detach(), ref.scale.detach(), rtol=1e-10, atol=1e-10)
