r"""
Shared helpers for the redundancy-certificate experiment (Agent 1).

Everything that touches the scglue internals lives here so that the
certificate, stationarity and evaluation scripts use one code path.
"""

import datetime
import hashlib
import json
import os
import platform
import socket
import subprocess
from math import ceil
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence

import anndata as ad
import networkx as nx
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

import scglue
from scglue.models.data import AnnDataset, DataLoader, GraphDataset, ParallelDataLoader
from scglue.num import normalize_edges

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
KEYS = ("rna", "atac")
REPS = {"rna": "X_pca", "atac": "X_lsi"}


# ------------------------------------------------------------------ config / io


def load_config(path: os.PathLike) -> dict:
    r"""Load a JSON config; ``"extends": "base.json"`` merges (shallowly) over a parent."""
    path = Path(path)
    with path.open() as f:
        cfg = json.load(f)
    parent = cfg.pop("extends", None)
    if parent:
        base = load_config(path.parent / parent)
        base.update(cfg)
        cfg = base
    cfg["_path"] = str(path)
    return cfg


def config_hash(cfg: Mapping) -> str:
    clean = {k: v for k, v in cfg.items() if not k.startswith("_")}
    return hashlib.sha256(json.dumps(clean, sort_keys=True).encode()).hexdigest()


def save_resolved_config(cfg: Mapping, out: Path) -> str:
    clean = {k: v for k, v in cfg.items() if not k.startswith("_")}
    digest = config_hash(cfg)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.resolved.json").write_text(json.dumps(clean, indent=2, sort_keys=True))
    (out / "config.sha256").write_text(digest + "\n")
    return digest


def sha256_file(path: os.PathLike) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_info() -> dict:
    def run(*args):
        return subprocess.run(["git", "-C", str(REPO), *args], capture_output=True,
                              text=True, check=False).stdout.strip()
    return dict(commit=run("rev-parse", "HEAD"), branch=run("branch", "--show-current"),
                dirty=bool(run("status", "--porcelain", "--untracked-files=no")))


def hardware() -> dict:
    info = dict(host=socket.gethostname(), platform=platform.platform(),
                python=platform.python_version(), torch=torch.__version__,
                scglue=scglue.__version__, cpus=os.environ.get("SLURM_CPUS_PER_TASK"),
                slurm_job_id=os.environ.get("SLURM_JOB_ID"),
                cuda=torch.cuda.is_available())
    if torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(0)
    return info


def now() -> str:
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def write_receipt(out: Path, cfg: Mapping, start: str, **fields) -> Path:
    receipt = dict(git=git_info(), config_sha256=config_hash(cfg),
                   config_path=cfg.get("_path"), seed=cfg.get("seed"),
                   start_time=start, end_time=now(), hardware=hardware())
    receipt.update(fields)
    path = Path(out) / "receipt.json"
    path.write_text(json.dumps(receipt, indent=2, default=_json_default))
    return path


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))


# ------------------------------------------------------------------------ data


def load_split(cfg: Mapping) -> pd.DataFrame:
    split = pd.read_csv(REPO / cfg["split_file"], dtype=str)
    expected = cfg["split_counts"]
    counts = split["partition"].value_counts().to_dict()
    if counts != expected:
        raise RuntimeError(f"Split counts {counts} != {expected}")
    return split


def load_adatas(cfg: Mapping, partition: str = "train", limit: Optional[int] = None,
                limit_seed: int = 0) -> Dict[str, ad.AnnData]:
    r"""
    Load the thesis held-out model inputs (train-only PCA / LSI) restricted to
    one partition. ``obs_names`` are the modality-specific model IDs
    (``rna_*`` / ``atac_*``), so no pairing is exposed to training.
    """
    split = load_split(cfg)
    adatas = {}
    for k in KEYS:
        a = ad.read_h5ad(cfg["data"][k])
        ids = split[f"{k}_model_id"]
        if not np.array_equal(a.obs_names.to_numpy(), ids.to_numpy()):
            raise RuntimeError(f"{k} obs_names do not follow the split file order")
        if not np.array_equal(a.obs["partition"].astype(str).to_numpy(), split["partition"].to_numpy()):
            raise RuntimeError(f"{k} partition column differs from split file")
        mask = (split["partition"] == partition).to_numpy()
        idx = np.flatnonzero(mask)
        if limit is not None and limit < idx.size:  # independent draw per modality
            idx = np.sort(np.random.default_rng(limit_seed + KEYS.index(k)).choice(idx, limit, replace=False))
        a = a[idx].copy()
        a.obs = a.obs[[]]  # drop everything (labels never reach training)
        adatas[k] = a
    return adatas


def configure(adatas: Mapping[str, ad.AnnData]) -> None:
    for k, a in adatas.items():
        scglue.models.configure_dataset(a, "NB", use_highly_variable=True, use_rep=REPS[k])


def attach_balancing(adatas: Mapping[str, ad.AnnData], checkpoint: os.PathLike) -> None:
    r"""
    Attach the fine-tuning balancing weights saved next to the checkpoint so
    that the checkpoint's data config (``use_dsc_weight``) can be replayed.
    Cells absent from the file (e.g. a smoke subsample) raise.
    """
    bw = pd.read_csv(Path(checkpoint).parent / "balancing_weights.csv.gz")
    for k, a in adatas.items():
        w = bw[bw.modality == k].set_index("obs_name")["balancing_weight"]
        a.obs["balancing_weight"] = w.reindex(a.obs_names).to_numpy()
        if a.obs["balancing_weight"].isna().any():
            raise RuntimeError(f"Missing balancing weights for {k}")


def load_graph(cfg: Mapping) -> nx.DiGraph:
    return nx.read_graphml(cfg["data"]["graph"])


def verify_inputs(cfg: Mapping, adatas: Mapping[str, ad.AnnData], graph: nx.Graph) -> dict:
    exp = cfg["expected"]
    n_self = nx.number_of_selfloops(graph)
    pairs = {frozenset((u, v)) for u, v in graph.edges() if u != v}
    found = dict(vertices=graph.number_of_nodes(), self_loops=n_self,
                 directed_nonself=graph.number_of_edges() - n_self, unique_pairs=len(pairs),
                 rna_hvf=int(adatas["rna"].var["highly_variable"].sum()),
                 atac_hvf=int(adatas["atac"].var["highly_variable"].sum()))
    bad = {k: (found[k], exp[k]) for k in exp if k in found and found[k] != exp[k]}
    if bad:
        raise RuntimeError(f"Input verification failed: {bad}")
    hvf = set(adatas["rna"].var_names[adatas["rna"].var["highly_variable"]]) | \
        set(adatas["atac"].var_names[adatas["atac"].var["highly_variable"]])
    if hvf != set(graph.nodes):
        raise RuntimeError("Graph vertices differ from highly variable features")
    return found


# ----------------------------------------------------------------------- model


def build_model(adatas, graph, seed: int, **init_kws) -> scglue.models.SCGLUEModel:
    return scglue.models.SCGLUEModel(adatas, sorted(graph.nodes), random_seed=seed, **init_kws)


def graph_triplet(model, graph) -> Dict[str, np.ndarray]:
    r"""eidx / ewt / esgn / enorm exactly as the trainer and ``encode_graph`` build them."""
    g = GraphDataset(graph, model.vertices)
    return dict(eidx=g.eidx, ewt=g.ewt, esgn=g.esgn, enorm=normalize_edges(g.eidx, g.ewt))


def set_trainer_graph(model, trip: Mapping[str, np.ndarray], dtype=torch.float32) -> None:
    dev = model.net.device
    model.trainer.eidx = torch.as_tensor(trip["eidx"], device=dev)
    model.trainer.enorm = torch.as_tensor(trip["enorm"], device=dev, dtype=dtype)
    model.trainer.esgn = torch.as_tensor(trip["esgn"], device=dev, dtype=dtype)


def propagation_matrix(trip: Mapping[str, np.ndarray], gate: Optional[np.ndarray] = None,
                       dtype=np.float64) -> sp.csc_matrix:
    r"""
    Sparse matrix ``A`` with ``A[t, s] = sum_e enorm_e * esgn_e * g_e`` over edges
    ``e = (s -> t)``, i.e. ``GraphConv(R) == A @ R``. Self-loops keep ``g = 1``.
    """
    sidx, tidx = trip["eidx"]
    val = trip["enorm"].astype(dtype) * trip["esgn"].astype(dtype)
    if gate is not None:
        val = np.where(sidx == tidx, val, val * np.asarray(gate, dtype=dtype))
    n = int(trip["eidx"].max()) + 1
    return sp.coo_matrix((val, (tidx, sidx)), shape=(n, n)).tocsc()


def relationship_ids(trip: Mapping[str, np.ndarray]) -> np.ndarray:
    r"""Undirected relationship id per directed edge (-1 for self-loops)."""
    s, t = trip["eidx"]
    lo, hi = np.minimum(s, t), np.maximum(s, t)
    key = lo.astype(np.int64) * (int(trip["eidx"].max()) + 1) + hi
    rid = pd.factorize(key)[0]
    rid[s == t] = -1
    # re-factorize so ids are contiguous over non-self edges
    rid[s != t] = pd.factorize(rid[s != t])[0]
    return rid


# --------------------------------------------------------------- fixed batches


def fixed_batches(model, adatas, graph, n_batches: int, seed: int, **kws) -> List[list]:
    r"""
    Materialize ``n_batches`` training-style minibatches (cells + graph sample)
    with the same dataset classes and sampling as ``SCGLUEModel.fit``. Batches
    are returned as CPU tensors so they can be replayed on any model variant.
    """
    return list(iter_batches(model, adatas, graph, n_batches, seed, **kws))


def iter_batches(model, adatas, graph, n_batches: int, seed: int, neg_samples: int = 10,
                 data_batch_size: int = 128, graph_batch_size: Optional[int] = None):
    r"""Streaming version of :func:`fixed_batches` (deterministic given ``seed``)."""
    data = AnnDataset([adatas[k] for k in model.net.keys],
                      [model.modalities[k] for k in model.net.keys], mode="train")
    gds = GraphDataset(graph, model.vertices, neg_samples=neg_samples,
                       weighted_sampling=True, deemphasize_loops=True)
    if graph_batch_size is None:
        graph_batch_size = ceil(gds.size / model.GRAPH_BATCHES)
    data.getitem_size = data_batch_size
    gds.getitem_size = graph_batch_size
    data.prepare_shuffle(num_workers=1, random_seed=seed)
    gds.prepare_shuffle(num_workers=1, random_seed=seed)
    loader = ParallelDataLoader(
        DataLoader(data, batch_size=1, shuffle=True, drop_last=False,
                   generator=torch.Generator().manual_seed(seed)),
        DataLoader(gds, batch_size=1, shuffle=True, drop_last=False,
                   generator=torch.Generator().manual_seed(seed)),
        cycle_flags=[True, True],
    )
    try:
        for i, batch in enumerate(loader):
            if i >= n_batches:
                break
            yield [t.clone() for t in batch]
    finally:
        data.clean()
        gds.clean()


def cast_batch(batch: Sequence[torch.Tensor], dtype) -> list:
    return [t.to(dtype) if t.is_floating_point() else t for t in batch]


LOSS_KEYS = ("g_nll", "g_kl", "g_elbo", "x_rna_nll", "x_rna_kl", "x_atac_nll",
             "x_atac_kl", "dsc_loss", "vae_loss", "gen_loss")


def batch_losses(model, batches, noise_seed: int, dtype=torch.float32, grad: bool = False):
    r"""
    Evaluate ``compute_losses`` on fixed batches in eval mode with matched
    reparameterization noise (``torch.manual_seed(noise_seed + i)`` per batch).
    """
    model.net.eval()
    trainer = model.trainer
    rows = []
    ctx = torch.enable_grad() if grad else torch.no_grad()
    with ctx:
        for i, b in enumerate(batches):
            torch.manual_seed(noise_seed + i)
            losses = trainer.compute_losses(trainer.format_data(cast_batch(b, dtype)), epoch=1)
            rows.append({k: float(losses[k].detach().double()) for k in LOSS_KEYS})
    return pd.DataFrame(rows)


def load_checkpoint(path: os.PathLike, compile_kws: Optional[Mapping] = None):
    r"""
    Load a saved model and register a trainer. ``SCGLUEModel.save`` does not
    persist the trainer; ``compile()`` with the defaults used for training
    restores the loss weights (it does not touch network parameters).
    """
    model = scglue.models.load_model(path)
    model.compile(**(compile_kws or {}))
    return model
