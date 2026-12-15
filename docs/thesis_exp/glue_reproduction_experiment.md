# Reproducing the original GLUE benchmark on the Fir cluster

**Branch:** `GLUE_Reproduction` (GLUE v0.2.0, upstream commit `38726c5`, plus three commits, July 2026)
**Results commit:** `731f9ba` (eight 250-cell metric files)
**Dataset:** 10x Multiome PBMC (human), 250 cells per modality, 8 subsamples; model seed 0
**Author:** Pegah Aryadoost (MSc thesis, Simon Fraser University). Runs on the Alliance Fir cluster, July 2026.

This document explains what this branch contains, why it was needed, what was run and found, and how to repeat it. It was written in December 2026 from the branch contents and the thesis research record; it does not add new runs.

---

## 1. Summary

- **Purpose.** Before modifying GLUE, establish that the original method and its benchmark workflow run correctly on Fir, and produce baseline numbers with the paper's own settings.
- **What was built.** Cluster scripts (`Run_On_fir/`) to install the environment, download the GLUE paper's preprocessed datasets, run smoke and full trainings on 10x PBMC, and run the paper's Snakemake evaluation for individual benchmark targets as Slurm array jobs. A list of the **240** benchmark targets (5 datasets × 6 subsample sizes × 8 subsamples) was generated.
- **What was completed and committed.** The 8 PBMC targets at 250 cells per modality (subsample seeds 0–7), with the paper's default hyperparameters.
- **Result.** Mean over the 8 subsamples: FOSCTTM **0.210 ± 0.003**, MAP 0.713 ± 0.023, NMI 0.662 ± 0.030, cell-type ASW 0.508, feature consistency 0.436. Every run trained and evaluated end to end (≈ 45 minutes each).
- **Consequence.** The original pipeline works on Fir. These files are the earliest thesis baseline; later thesis work moved to scglue 0.4.1 and a train/validation/test protocol, so these numbers are not directly comparable to the December 2026 experiments.

---

## 2. Background and motivation

GLUE (Cao & Gao, *Nature Biotechnology* 2022) integrates unpaired single-cell RNA and ATAC data with a guidance graph linking genes to peaks. The paper benchmarks it on five datasets, subsampled to 250–8,000 cells per modality, with paired data used only to score the result (FOSCTTM, which needs the true pairs).

The thesis modifies GLUE's graph encoder (GAT-GLUE, GATED-GLUE). Before any modification can be judged, two things must hold:
1. the original code runs on the cluster, with a working environment and data
2. its outputs match what the benchmark workflow is meant to produce

This branch does both for the smallest PBMC setting.

---

## 3. Setup

### 3.1 Code and environment

- **Code:** upstream GLUE v0.2.0 (`38726c5`), unchanged. All additions are in `Run_On_fir/`.
- **Environment:** a micromamba environment from `Run_On_fir/env/env.conda-only.yaml` (a working modification of the original `env.original.yaml`, also kept), activated by `Run_On_fir/activate_glue.sh`. R/packrat setup was attempted for the R-based preprocessing (`r/setup_packrat_r.sh`).

### 3.2 Data

`data/download_glue_datasets_array.sh` downloads the paper's 15 preprocessed `.h5ad` files from the authors' FTP server (Chen-2019, Ma-2020, 10x PBMC, Muto-2021, Yao-2021 RNA/ATAC, plus the atlas and triple-omics files). `validate_all_h5ad_backed.sh` checks them in backed mode. The `run_frags2rna_*.sh` scripts produce the FRAGS2RNA gene-activity inputs used by some benchmark methods.

### 3.3 Benchmark target

Each target is one path in the paper's Snakemake tree, for example:

```
results/raw/10x-Multiome-Pbmc10k/subsample_size:250-subsample_seed:0/
  gene_region:combined-extend_range:0-corrupt_rate:0.0-corrupt_seed:0/
  GLUE/dim:50-alt_dim:100-hidden_depth:2-hidden_dim:256-dropout:0.2-
  lam_graph:0.02-lam_align:0.05-neg_samples:10/seed:0/metrics.yaml
```

That is: 250 cells per modality; guidance graph from gene body + 2 kb promoter (`gene_region=combined`, `extend_range=0`), uncorrupted; latent dimension 50; PCA/LSI 100; two hidden layers of 256; dropout 0.2; `lam_graph=0.02`; `lam_align=0.05`; 10 negative samples; model seed 0. Snakemake runs `run_GLUE.py` (pretrain → balancing → fine-tune) and then the evaluation scripts.

### 3.4 Metrics

Computed by the paper's own scripts on all cells of the subsample (this is the paper's transductive protocol; there is no held-out split):
- **FOSCTTM** (lower is better): fraction of cells closer to a cell than its true partner in the other modality.
- **MAP, NMI, cell-type ASW, graph connectivity:** how well cell types are kept together.
- **Batch ASW, Seurat alignment score (SAS):** how well the modalities mix.
- **Neighbour conservation:** how well each modality's own neighbourhoods are kept.
- **Feature consistency:** agreement of feature embeddings with a full-data reference.

---

## 4. Procedure

1. Create the environment; download and validate the datasets.
2. Smoke-train GLUE on 10x PBMC (`training/smoke_train_10x_glue.sh`), then a full-data training (`training/train_10x_full_glue.sh`).
3. Generate the 240 benchmark targets (`evaluation/make_glue_official_targets.sh`).
4. Run the 250- and 500-cell targets as a Slurm array (`evaluation/run_glue_250_500_array.sh`, 80 tasks, `%8`), or one target at a time (`run_eval_glue_one_target.sh`).
5. Commit the 8 completed 250-cell PBMC metric files.

---

## 5. Results

### 5.1 The eight 250-cell PBMC runs

| Subsample | MAP | NMI | Cell ASW | Batch ASW | Graph conn. | SAS | FOSCTTM | Neighbour cons. | Feature cons. |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.745 | 0.678 | 0.507 | 0.923 | 0.921 | 1.000 | 0.207 | 0.139 | 0.437 |
| 1 | 0.709 | 0.652 | 0.505 | 0.949 | 0.915 | 1.000 | 0.207 | 0.150 | 0.444 |
| 2 | 0.715 | 0.673 | 0.508 | 0.895 | 0.891 | 1.000 | 0.215 | 0.139 | 0.427 |
| 3 | 0.713 | 0.669 | 0.504 | 0.915 | 0.862 | 1.000 | 0.212 | 0.136 | 0.426 |
| 4 | 0.731 | 0.692 | 0.512 | 0.924 | 0.887 | 1.000 | 0.211 | 0.154 | 0.439 |
| 5 | 0.705 | 0.681 | 0.507 | 0.923 | 0.877 | 1.000 | 0.212 | 0.129 | 0.433 |
| 6 | 0.667 | 0.659 | 0.506 | 0.906 | 0.832 | 1.000 | 0.207 | 0.139 | 0.431 |
| 7 | 0.717 | 0.594 | 0.513 | 0.930 | 0.887 | 1.000 | 0.209 | 0.138 | 0.449 |
| **Mean ± SD** | **0.713 ± 0.023** | **0.662 ± 0.030** | **0.508 ± 0.003** | **0.921 ± 0.016** | **0.884 ± 0.028** | **1.000** | **0.210 ± 0.003** | **0.140 ± 0.008** | **0.436 ± 0.008** |

Each file also records the exact `run_GLUE.py` command and the wall time (2,635–2,864 s per target for training plus evaluation).

### 5.2 Reading the numbers

- **FOSCTTM ≈ 0.21 at 250 cells** means a cell's true partner is, on average, closer than about 79% of the other cells. With only 250 cells per modality, alignment is coarse; the paper's subsampling analysis shows performance improving with more cells, which the thesis later confirmed (≈ 0.05 at 2,000 cells; see `GATED_GLUE`).
- **SAS = 1.000 in every run** is a ceiling effect at this size, so it does not discriminate here.
- **The spread across subsamples is small for FOSCTTM** (SD 0.003) but larger for MAP and NMI (SD 0.02–0.03), so label-based metrics need several subsamples to compare methods at 250 cells.

### 5.3 Relation to the thesis architecture comparison

The thesis research record reports a GCN FOSCTTM of 0.2249 at 250 cells (mean of subsamples 0–2). These files give 0.2098 for the same three subsamples, so the thesis table's GCN column came from a separate GCN run set, not from these files. Use these files as the reproduction record, not as the source of that table.

---

## 6. What this means for the thesis

- The original GLUE code, environment, data and evaluation workflow run end to end on Fir.
- These are the first thesis baseline numbers and the template for every later benchmark run (same targets, same hyperparameters).
- The remaining 232 targets were generated but are not committed here; their completion is not established by this branch.

---

## 7. Limitations

- **Only 8 of 240 targets** are recorded, all PBMC at 250 cells.
- **One model seed** (0) per subsample.
- **No numerical comparison with the paper's published values** is included.
- **GLUE v0.2.0**, not the scglue 0.4.1 used by the December 2026 experiments. Positive-edge sampling, defaults and the paired-data API differ between versions.
- **Transductive evaluation:** preprocessing and metrics use all cells of the subsample.
- **Hard-coded paths:** the scripts assume `/project/6001426/paa40/GlUE_Exp/GLUE` and a micromamba environment there, which may no longer exist after the December 2026 storage cleanup. They are historical recipes; see `integration/thesis-release-candidate` (`historical/reproduction/`) for the preserved copy and its caveats.

---

## 8. Reproducibility

### 8.1 Files

| What | Where |
|---|---|
| Cluster scripts | `Run_On_fir/` (see its `README.md`) |
| Environment specs | `Run_On_fir/env/env.original.yaml`, `env.conda-only.yaml` |
| Target lists | `Run_On_fir/evaluation/glue_official_targets.txt` (240), `glue_targets_250_500.txt` (80) |
| Results | `evaluation/results/raw/10x-Multiome-Pbmc10k/subsample_size:250-subsample_seed:{0..7}/…/seed:0/metrics.yaml` |

### 8.2 Commands (adjust the hard-coded paths first)

```bash
# environment
micromamba create -f Run_On_fir/env/env.conda-only.yaml -p <env_dir>
# data (Slurm array of 15 downloads)
sbatch Run_On_fir/data/download_glue_datasets_array.sh
bash   Run_On_fir/data/validate_all_h5ad_backed.sh
# targets and evaluation
bash   Run_On_fir/evaluation/make_glue_official_targets.sh
sbatch Run_On_fir/evaluation/run_glue_250_500_array.sh     # 80 tasks, %8
```

From `evaluation/`, a single target can also be built directly:

```bash
snakemake -s workflow/Snakefile --configfile config/config.yaml -j1 -pr <target path>
```

### 8.3 Checking a reproduction

FOSCTTM for the 250-cell PBMC targets should be close to 0.21, with SAS at 1.0. Exact values depend on library versions and hardware.
