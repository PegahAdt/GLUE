r"""
Compute SCGLUE losses on a fixed synthetic batch with a fixed seed.

Run as a script: ``python _fixed_batch.py <scglue_parent_dir> [extra_kwargs_json]``.
``<scglue_parent_dir>`` is put first on ``sys.path`` so that either an
untouched copy of upstream ``scglue`` or this branch's ``scglue`` is imported.
Prints a JSON dict of exact (``float.hex``) loss values and the resolved
``scglue.__file__``. Also importable (``build`` / ``fixed_losses``) for in-process tests.
"""
import json
import sys


def build(scglue, model_kwargs=None, compile_kwargs=None):
    import anndata as ad
    import networkx as nx
    import numpy as np
    import pandas as pd

    rs = np.random.RandomState(0)
    n, n_gene, n_peak = 64, 8, 12
    genes = [f"g{i}" for i in range(n_gene)]
    peaks = [f"p{i}" for i in range(n_peak)]
    rna = ad.AnnData(
        X=rs.poisson(3.0, size=(n, n_gene)).astype(np.float32),
        obs=pd.DataFrame(index=[f"c{i}_RNA" for i in range(n)]),
        var=pd.DataFrame(index=genes),
    )
    atac = ad.AnnData(
        X=rs.poisson(0.5, size=(n, n_peak)).astype(np.float32),
        obs=pd.DataFrame(index=[f"c{i}_ATAC" for i in range(n)]),
        var=pd.DataFrame(index=peaks),
    )
    scglue.models.configure_dataset(rna, "NB", use_highly_variable=False)
    scglue.models.configure_dataset(atac, "NB", use_highly_variable=False)

    graph = nx.MultiDiGraph()
    for v in genes + peaks:
        graph.add_edge(v, v, weight=1.0, sign=1)
    for j, p in enumerate(peaks):
        for g in (genes[j % n_gene], genes[(3 * j + 1) % n_gene]):
            w = float(rs.uniform(0.2, 1.0))
            graph.add_edge(g, p, weight=w, sign=1)
            graph.add_edge(p, g, weight=w, sign=1)
    vertices = sorted(graph.nodes)

    model = scglue.models.SCGLUEModel(
        {"rna": rna, "atac": atac}, vertices, random_seed=0, **(model_kwargs or {})
    )
    model.compile(**(compile_kwargs or {}))
    gd = scglue.models.data.GraphDataset(graph, model.vertices, neg_samples=1)
    return model, rna, atac, gd


def fixed_losses(scglue, model_kwargs=None, compile_kwargs=None):
    import numpy as np
    import torch

    model, rna, atac, gd = build(scglue, model_kwargs, compile_kwargs)
    trainer, net = model.trainer, model.net
    device = net.device
    trainer.eidx = torch.as_tensor(gd.eidx, device=device)
    trainer.enorm = torch.as_tensor(
        scglue.num.normalize_edges(gd.eidx, gd.ewt), device=device
    )
    trainer.esgn = torch.as_tensor(gd.esgn, device=device)
    trainer.align_burnin = None

    # Fixed edge minibatch: every positive edge plus the same number of
    # deterministic non-edges (target 0)
    rs = np.random.RandomState(1)
    neg = rs.randint(0, gd.vnum, size=gd.eidx.shape)
    eidx = np.concatenate([gd.eidx, neg], axis=1)
    ewt = np.concatenate([np.ones(gd.eidx.shape[1]), np.zeros(neg.shape[1])])
    esgn = np.concatenate([gd.esgn, np.ones(neg.shape[1])])

    n = rna.n_obs
    data = (
        [torch.as_tensor(rna.X), torch.as_tensor(atac.X)]
        + [torch.empty(n, 0), torch.empty(n, 0)]
        + [torch.zeros(n, dtype=torch.int64)] * 2
        + [torch.full((n,), -1, dtype=torch.int64)] * 2
        + [torch.ones(n)] * 2
        + [torch.empty(0)]
        + [
            torch.as_tensor(eidx, dtype=torch.int64),
            torch.as_tensor(ewt, dtype=torch.float32),
            torch.as_tensor(esgn, dtype=torch.float32),
        ]
    )
    net.train()
    torch.manual_seed(123)
    losses = trainer.compute_losses(trainer.format_data(data), epoch=1)
    return model, losses


def main():
    sys.path.insert(0, sys.argv[1])
    import scglue  # pylint: disable=import-outside-toplevel

    kwargs = json.loads(sys.argv[2]) if len(sys.argv) > 2 else {}
    _, losses = fixed_losses(scglue, **kwargs)
    print(
        json.dumps(
            {
                "scglue_file": scglue.__file__,
                "losses": {k: float(v.item()).hex() for k, v in losses.items()},
            }
        )
    )


if __name__ == "__main__":
    main()
