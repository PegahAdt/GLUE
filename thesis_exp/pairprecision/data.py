"""Data loading for the pair-precision sweep (SHARE-seq Ma-2020, thesis held-out split).

Inputs (read-only, owned by Pegah):
  * Thesis Experiment-J held-out cohort (split seed 8036221; PCA/LSI fit on training cells only):
      /scratch/paa40/gated_frozen_gate_training/inputs/shareseq_heldout/{rna,atac}.h5ad
  * Guidance graph: /project/6001426/paa40/GlUE_Exp/GLUE/evaluation/shareseq_ma2020/data/guidance.graphml.gz
  * Split + evaluation-only labels: copied into this branch as split_shareseq.csv.gz
    (sha256 dd350716...dc24b, identical to the thesis evaluation_only/cells.csv.gz).

The held-out h5ads carry obfuscated per-modality IDs (rna_XXXXXXX / atac_XXXXXXX) and a
`partition` column; the split CSV maps them to the original SHARE-seq barcode (`cell_id`).
Cell-type labels are only attached for evaluation / diagnostics.
"""
import hashlib
import os
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
HELDOUT = Path("/scratch/paa40/gated_frozen_gate_training/inputs/shareseq_heldout")
GRAPH = Path("/project/6001426/paa40/GlUE_Exp/GLUE/evaluation/shareseq_ma2020/data/guidance.graphml.gz")
SPLIT = HERE / "split_shareseq.csv.gz"
EXPECTED = dict(cells=32231, rna_features=2000, atac_features=45464,
                counts={"train": 26107, "validation": 2901, "test": 3223},
                graph_vertices=47464, graph_nonself=91300, graph_pairs=45650, graph_loops=47464)
REPS = {"rna": "X_pca", "atac": "X_lsi"}
SUFFIX = {"rna": "_RNA", "atac": "_ATAC"}


def sha256_file(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def out_root() -> Path:
    return Path(os.environ.get("PP_OUT", f"/scratch/{os.environ['USER']}/glue_thesis_exp/pairprecision/outputs"))


def cache_dir() -> Path:
    return out_root() / "inputs"


def read_split() -> pd.DataFrame:
    split = pd.read_csv(SPLIT, dtype=str)
    counts = split.partition.value_counts().to_dict()
    if counts != EXPECTED["counts"] or not split.cell_id.is_unique:
        raise RuntimeError(f"Split does not match thesis counts: {counts}")
    if (split.rna_cell_type != split.atac_cell_type).any():
        raise RuntimeError("RNA/ATAC labels disagree")
    return split


def build_cache(force: bool = False) -> dict:
    """LEGACY (non-canonical Experiment-J preprocessing). Write highly-variable-feature subsets of the held-out cohort to scratch (run once, in a job)."""
    cdir = cache_dir()
    cdir.mkdir(parents=True, exist_ok=True)
    record = {}
    for mod in ("rna", "atac"):
        dst = cdir / f"{mod}_hv.h5ad"
        if force or not dst.exists():
            src = ad.read_h5ad(HELDOUT / f"{mod}.h5ad")
            src = src[:, src.var["highly_variable"].to_numpy()].copy()
            src.var = src.var[["highly_variable"]].copy()
            src.obs = src.obs[["partition"]].copy()
            src.obsm = {REPS[mod]: np.asarray(src.obsm[REPS[mod]], dtype=np.float32)}
            src.uns = {}
            tmp = dst.with_suffix(".tmp.h5ad")
            src.write_h5ad(tmp, compression="gzip")
            tmp.rename(dst)
        record[mod] = dict(path=str(dst), sha256=sha256_file(dst))
    return record


def load_cohort(source: str = "canonical") -> dict:
    """Return {'rna','atac'}: AnnData of training + validation cells (no test cells), sorted by cell_id,
    obs_names '<cell_id>_RNA' / '<cell_id>_ATAC'. source='canonical' (default; canonical_prep.py output) or
    'legacy_heldout' (thesis Experiment-J preprocessing; only for the non-canonical sensitivity runs)."""
    split = read_split().set_index("cell_id")
    out = {}
    for mod in ("rna", "atac"):
        if source == "canonical":
            adata = ad.read_h5ad(cache_dir() / f"{mod}_canonical.h5ad")
            cell_id = adata.obs["cell_id"].astype(str).to_numpy()
        else:
            adata = ad.read_h5ad(cache_dir() / f"{mod}_hv.h5ad")
            id2cell = pd.Series(split.index.to_numpy(), index=split[f"{mod}_model_id"].to_numpy())
            cell_id = id2cell.loc[adata.obs_names].to_numpy()
        part = split.loc[cell_id, "partition"].to_numpy()
        if source != "canonical" and not np.array_equal(part, adata.obs["partition"].astype(str).to_numpy()):
            raise RuntimeError("Partition drift between split CSV and h5ad")
        adata.obs = pd.DataFrame(dict(
            cell_id=cell_id, partition=part,
            cell_type=split.loc[cell_id, f"{mod}_cell_type"].to_numpy(),
            domain="RNA" if mod == "rna" else "ATAC",
        ), index=pd.Index(cell_id + SUFFIX[mod]))
        adata = adata[adata.obs.partition.to_numpy() != "test"]
        adata = adata[np.argsort(adata.obs.cell_id.to_numpy(), kind="stable")].copy()
        out[mod] = adata
    n = EXPECTED["counts"]["train"] + EXPECTED["counts"]["validation"]
    if out["rna"].shape != (n, EXPECTED["rna_features"]) or out["atac"].shape != (n, EXPECTED["atac_features"]):
        raise RuntimeError(f"Unexpected shapes {out['rna'].shape} {out['atac'].shape}")
    if not np.array_equal(out["rna"].obs.cell_id.to_numpy(), out["atac"].obs.cell_id.to_numpy()):
        raise RuntimeError("Modalities not aligned after sorting")
    return out


def training_ids(cohort: dict, setting: str, smoke_n=None):
    """Cell IDs used for RNA and ATAC training. Deterministic (seed 0), independent of model seed."""
    ids = np.sort(cohort["rna"].obs.cell_id[cohort["rna"].obs.partition == "train"].to_numpy())
    if smoke_n:
        ids = np.sort(np.random.default_rng(0).choice(ids, smoke_n, replace=False))
    if setting == "S1":
        return ids, ids
    if setting == "S2":
        perm = np.random.default_rng(0).permutation(ids)
        half = perm.size // 2
        return np.sort(perm[:half]), np.sort(perm[half:])
    raise ValueError(setting)


def subset(adata, ids):
    idx = pd.Index(adata.obs.cell_id.to_numpy()).get_indexer(ids)
    if (idx < 0).any():
        raise KeyError("Missing cell IDs")
    return adata[idx].copy()


def verify_graph(graph) -> dict:
    loops = sum(1 for u, v in graph.edges() if u == v)
    nonself = graph.number_of_edges() - loops
    pairs = len({frozenset((u, v)) for u, v in graph.edges() if u != v})
    got = dict(graph_vertices=graph.number_of_nodes(), graph_nonself=nonself, graph_pairs=pairs, graph_loops=loops)
    for k, v in got.items():
        if v != EXPECTED[k]:
            raise RuntimeError(f"Graph mismatch {k}: {v} != {EXPECTED[k]}")
    return got
