r"""
Tests for the ablation2x2 flags: ``message_passing`` (graph encoder) and
``graph_nll_weight`` (trainer / compile). Defaults must reproduce upstream.
"""
import json
import pathlib
import subprocess
import sys
import tarfile
import io

import pytest
import torch

import scglue
from scglue.models.nn import GraphConv

from ._fixed_batch import fixed_losses

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[2]
SCRIPT = HERE / "_fixed_batch.py"


def _run(parent, kwargs=None):
    cmd = [sys.executable, str(SCRIPT), str(parent)]
    if kwargs is not None:
        cmd.append(json.dumps(kwargs))
    out = subprocess.run(cmd, check=True, capture_output=True, text=True, cwd=parent)
    return json.loads(out.stdout.strip().splitlines()[-1])


@pytest.fixture(scope="module")
def upstream_tree(tmp_path_factory):
    r"""Untouched ``scglue`` package from ``origin/master``."""
    dest = tmp_path_factory.mktemp("upstream")
    archive = subprocess.run(
        ["git", "-C", str(REPO), "archive", "origin/master", "scglue"],
        check=True, capture_output=True,
    ).stdout
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        tar.extractall(dest)
    return dest


def test_defaults_identical_to_upstream(upstream_tree):
    up = _run(upstream_tree)
    ours = _run(REPO)
    explicit = _run(REPO, {"model_kwargs": {"message_passing": True},
                           "compile_kwargs": {"graph_nll_weight": 1.0}})
    assert up["scglue_file"].startswith(str(upstream_tree))
    assert ours["scglue_file"].startswith(str(REPO))
    assert up["losses"] == ours["losses"]  # bitwise (float.hex) equality
    assert up["losses"] == explicit["losses"]


def test_default_attributes():
    model, _ = fixed_losses(scglue)
    assert model.net.g2v.message_passing is True
    assert model.trainer.graph_nll_weight == 1.0


@pytest.mark.parametrize("weight, expected", [(1.0, 1.0), (0.0, 0.0)])
def test_graph_nll_weight_gradient(weight, expected):
    model, losses = fixed_losses(scglue, compile_kwargs={"graph_nll_weight": weight})
    trainer = model.trainer
    k = len(model.net.keys)
    d_nll, d_kl = torch.autograd.grad(
        losses["vae_loss"], [losses["g_nll"], losses["g_kl"]], retain_graph=True
    )
    assert d_nll.item() == pytest.approx(expected * trainer.lam_graph * k)
    # g_kl is kept regardless of graph_nll_weight
    assert d_kl.item() == pytest.approx(trainer.lam_graph * k * trainer.lam_kl)
    assert d_kl.item() > 0


def test_graph_nll_weight_zero_parameter_gradients():
    r"""With weight 0 the parameter gradients equal those of the loss with the
    g_nll term removed by hand from the default-weight loss."""
    torch.manual_seed(0)
    m0, l0 = fixed_losses(scglue, compile_kwargs={"graph_nll_weight": 0.0})
    m1, l1 = fixed_losses(scglue)
    k = len(m1.net.keys)
    manual = l1["vae_loss"] - m1.trainer.lam_graph * k * l1["g_nll"]
    assert torch.allclose(l0["vae_loss"], manual)
    g0 = torch.autograd.grad(l0["vae_loss"], [m0.net.g2v.vrepr])[0]
    g1 = torch.autograd.grad(manual, [m1.net.g2v.vrepr])[0]
    assert torch.allclose(g0, g1, atol=1e-7)


def test_message_passing_false_skips_graphconv(monkeypatch):
    calls = {"n": 0}
    orig = GraphConv.forward

    def counting(self, *args, **kwargs):
        calls["n"] += 1
        return orig(self, *args, **kwargs)

    monkeypatch.setattr(GraphConv, "forward", counting)
    fixed_losses(scglue)
    assert calls["n"] > 0  # sanity: default path uses GraphConv
    calls["n"] = 0
    model, losses = fixed_losses(scglue, model_kwargs={"message_passing": False})
    assert calls["n"] == 0
    assert model.net.g2v.message_passing is False
    assert torch.isfinite(losses["vae_loss"])
    # Graph encoder output is then a function of vrepr only
    g2v = model.net.g2v
    v = g2v(model.trainer.eidx, model.trainer.enorm, model.trainer.esgn)
    assert torch.allclose(v.mean, g2v.loc(g2v.vrepr))
    assert calls["n"] == 0
