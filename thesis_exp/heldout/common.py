"""Shared helpers for the held-out edge-scoring experiment (thesis_exp/heldout).

Inputs are resolved in config files; see configs/inputs.json and docs/thesis_exp/heldout_report.md.
"""
import hashlib
import json
import os
import pathlib
import platform
import socket
import subprocess
import time

import anndata as ad
import networkx as nx
import numpy as np
import pandas as pd

import scglue

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parent.parent
OUT = pathlib.Path(os.environ.get("HELDOUT_OUT", f"/scratch/{os.environ.get('USER', 'user')}/glue_thesis_exp/heldout/outputs"))

DIST_BINS = [0, 2_000, 10_000, 50_000, 150_000, np.inf]
DIST_LABELS = ["[0,2kb)", "[2,10kb)", "[10,50kb)", "[50,150kb)", ">=150kb"]


def load_json(path):
    with open(path) as f:
        return json.load(f)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_obj(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def inputs():
    return load_json(HERE / "configs" / "inputs.json")


def read_pairs(graph: nx.Graph, genes) -> pd.DataFrame:
    """Unique gene-peak relationships of a guidance graph (non-self edges, gene side first)."""
    genes = set(genes)
    pairs = set()
    for u, v in graph.edges():
        if u == v:
            continue
        if u in genes and v not in genes:
            pairs.add((u, v))
        elif v in genes and u not in genes:
            pairs.add((v, u))
        else:
            raise ValueError(f"Edge {u}-{v} is not gene-peak")
    df = pd.DataFrame(sorted(pairs), columns=["gene", "peak"])
    return df


def tss_distance(pairs: pd.DataFrame, rna_var: pd.DataFrame, atac_var: pd.DataFrame) -> np.ndarray:
    """Signed-free distance (bp) from the gene's strand-specific TSS to the nearest base of the peak; 0 if it overlaps."""
    g = rna_var.loc[pairs["gene"]]
    p = atac_var.loc[pairs["peak"]]
    tss = np.where(g["strand"].to_numpy() == "-", g["chromEnd"].to_numpy() - 1, g["chromStart"].to_numpy())
    ps, pe = p["chromStart"].to_numpy(), p["chromEnd"].to_numpy()
    assert (g["chrom"].to_numpy() == p["chrom"].to_numpy()).all()
    d = np.where(tss < ps, ps - tss, np.where(tss >= pe, tss - pe + 1, 0))
    return d.astype(np.int64)


def dist_bin(d):
    return pd.cut(d, DIST_BINS, right=False, labels=DIST_LABELS)


def git_info():
    def run(*a):
        return subprocess.run(["git", "-C", str(REPO), *a], capture_output=True, text=True).stdout.strip()
    return {
        "commit": run("rev-parse", "HEAD"),
        "branch": run("branch", "--show-current"),
        "dirty": bool(run("status", "--porcelain", "--untracked-files=no")),
    }


def hardware():
    info = {"host": socket.gethostname(), "platform": platform.platform(),
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID")}
    try:
        import torch
        info["torch"] = torch.__version__
        info["cuda"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
    except Exception:  # pragma: no cover
        pass
    return info


def now():
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")
