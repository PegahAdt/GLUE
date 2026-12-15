# ablation2x2: message passing vs graph likelihood (Agent 2)

Branch `exp/graph-ablation-2x2` (from `origin/master` 5a30146, scglue 0.4.1).
Code: `thesis_exp/ablation2x2/`, tests: `tests/thesis_exp/ablation2x2/`.
Large outputs: `/scratch/paa40/glue_thesis_exp/ablation2x2/outputs/` (not in git).

## Decisions log

| Date | Item | Options found | Choice | Reason | Evidence |
|---|---|---|---|---|---|
| 2026-12-14 | Clone location | Brief: `/project/.../GlUE_Exp/ablation2x2` | Moved to `/scratch/paa40/glue_thesis_exp/ablation2x2/repo`; the first `/project` clone (clean, no commits) was deleted | `def-chauvec` `/project` was at 4,997K/5,000K files: installing torch failed with "Disk quota exceeded". Pegah approved the move | `diskusage_report` |
| 2026-12-14 | Python env | Other agents' venvs; conda env in `GlUE_Exp/GLUE/conda` (not to be used) | Own venv `/scratch/.../ablation2x2/venv` for login-node tests; fresh venv in `$SLURM_TMPDIR` per job from `requirements.txt` (wheelhouse, `--no-index`) | Cluster policy and Pegah's instruction | `thesis_exp/ablation2x2/slurm/job_env.sh`, `requirements.txt` |
| 2026-12-14 | `leidenalg` (needed by `estimate_balancing_weight`) | No plain wheel resolves (needs python-igraph) | `module load gcc/12.3 igraph/0.10.13` (provides python-igraph 0.11.8) + `leidenalg==0.10.2` | Only working wheelhouse route | `job_env.sh` |
| 2026-12-14 | numba threading | Note from the edgecontrib agent: numba's `omp` layer can segfault in SVD | `NUMBA_THREADING_LAYER=workqueue` in jobs | Preventive | `job_env.sh` |
| 2026-12-14 | SHARE-seq data | `GlUE_Exp/GLUE/evaluation/shareseq_ma2020/data/{rna,atac}_prepared.h5ad`, `guidance.graphml.gz` (referenced by thesis manifests); raw `Ma-2020-*.h5ad` | Thesis manifests' `*_prepared` + `guidance.graphml.gz` | Verified: 32,231 cells per modality with identical order, 2,000 HVGs, graph has 47,464 vertices / 45,650 pairs / 91,300 non-self edges / 47,464 loops, 45,464 graph peaks. SHA-256 match the Experiment J receipt | `prepare_receipt_shareseq.json` |
| 2026-12-14 | SHARE-seq split | Thesis Experiment J split (`/scratch/paa40/gated_frozen_gate_training/inputs/shareseq_heldout/evaluation_only/cells.csv.gz`, split seed 8036221) | Used it | Counts 26,107/2,901/3,223, all IDs present, membership SHA-256 `6387be1f…` matches `DATASET.json` | `split_shareseq.csv` |
| 2026-12-14 | PBMC data | `data/dataset/10x-Multiome-Pbmc10k-{RNA,ATAC}.h5ad` (thesis `config.yaml`, linked from `results_gcn_h100/raw/...`); `-glue-ready` copies in `/project/.../GLUE/GLUE/data/dataset` | Thesis `config.yaml` files + `results_gcn_h100/.../sub.graphml.gz` | `sub.graphml.gz` matches exactly: 15,205 vertices, 13,493 pairs, 26,986 non-self, 15,205 loops. The `full`/`-guidance` graphs (136,289 vertices) do not. 9,631 cells | `prepare_receipt_pbmc.json` |
| 2026-12-14 | PBMC split | No thesis split | Brief's deterministic procedure (sorted IDs, `default_rng(0).permutation`, floor 81%/9%) → 7,801/866/964 | Brief | `split_pbmc.csv` (membership SHA-256 `63644045…`) |
| 2026-12-14 | Label key | `cell_type` (22 levels SHARE-seq, 19 PBMC) | `cell_type` | Used by thesis evaluation scripts and present in both | receipts |
| 2026-12-14 | Slurm | `sacct`: recent successful thesis GPU jobs use `def-chauvec_gpu`, `gres/gpu:nvidia_h100_80gb_hbm3_1g.10gb=1`, 4 CPUs, ~30 min, ~8 GB RSS | `--account=def-chauvec --gpus=nvidia_h100_80gb_hbm3_1g.10gb:1 --cpus-per-task=4 --mem=24G`; prep on CPU (`def-chauvec`, 4 CPU, 48G) | Matches successful jobs and Fir docs (`Fir.md`, MIG section) | `slurm/*.sbatch` |
| 2026-12-14 | Training recipe | `run_GLUE.py` (thesis) vs `scglue.models.fit_SCGLUE` | `fit_SCGLUE` with default hyperparameters (pretrain → balancing → fine-tune) | Same two-stage recipe as `run_GLUE.py`; flags go through `init_kws`/`compile_kws` | `train.py` |
| 2026-12-14 | Preprocessing | Thesis: PCA/LSI fitted on all cells (transductive) | Same pipeline as `run_GLUE.py` (normalize_total → HVG → log1p → scale(10) → PCA 100; TF-IDF/LSI 100 on all peaks), but every statistic fitted on **training cells only** and projected onto validation cells; test cells dropped before preprocessing | Keeps validation cells unseen; identical in spirit to Experiment J | `prepare.py` |
| 2026-12-14 | Rewiring | — | Double-edge swaps on unique gene–peak pairs (10 accepted swaps per pair, stop once survival < 1%), graph seed 0; loops kept; every new pair inherits (weight, sign) of the pair it replaces at its gene end | All original non-self weights are 1.0 and signs +1, so the multiset is trivially preserved; degrees checked exactly | Survival: SHARE-seq 0.142% (65/45,650), PBMC 0.170% (23/13,493) |
| 2026-12-14 | Graph-NLL diagnostic | "held-out sample of positive and negative edges" | Fixed probe set (seed 0): 2,000 positive pairs from the **original** graph + 20,000 non-pairs, scored with posterior-mean feature embeddings after training | Removing edges from training would change the "original graph" conditions. Positives are therefore in-training for C1–C4 and (≥99.9%) absent from training for C5/C6. Reported as a probe, not as a held-out generalization test | `probe_edges.csv`, `evaluate.py` |
| 2026-12-14 | Flags | — | `SCGLUEModel(message_passing=True)` → `GraphEncoder`; `compile(graph_nll_weight=1.0)` → `SCGLUETrainer`. Defaults bitwise-identical to an untouched `origin/master` copy | Brief | `tests/thesis_exp/ablation2x2/test_flags.py` |
| 2026-12-14 | Smoke test | Brief: 1 seed, ≤3 epochs, ≤2,000 cells | All 16 (dataset × setting × condition) configs, seed 0, `max_epochs=3` per stage, 2,000 training cells per modality, bundled in **one** GPU job | Exercises every flag and evaluation path with one allocation | `manifest_smoke.txt` |
| 2026-12-14 | Smoke result (job 10687007) | — | 16/16 configs completed in 17 min on one MIG 1g.10gb slice; commit f415be6, clean tree; balancing weights finite; C3/C4 weighted `g_nll` exactly 0; peak RSS 5.1 GB | Pass | `results_summary_smoke.csv` |
| 2026-12-14 | GPU-hour estimate (STOP 1 → log) | Full grid 48 fits | scglue caps each stage at 48/lr = 24,000 steps; measured ≈0.14 s/step on 1g.10gb ⇒ worst case ≈2 h/fit, typical (early stop) ≈1 h/fit. Counting **MIG slice-hours as GPU-hours** (conservative; they are 1/8-GPU): full grid ≈48 h typical / 96 h worst > 60 h budget | Launch the reduced grid first: SHARE-seq S1 C1–C6 + S2 C1–C4 (30 fits, ≈30 h typical / 60 h worst). S2 C5/C6 (6 fits) and PBMC (12 fits) are added only if measured usage leaves budget | Budget rule in the addendum | array 10693566 (`manifest_shareseq.txt` lines 1–30, `%8`) |
| 2026-12-14 | Canonical configuration check | `fit_SCGLUE` (used for array 10693566 and smoke 10687007) vs explicit `run_GLUE.py` two-stage procedure | Switched `train.py` to the explicit procedure. All earlier fits are **non-canonical** | `fit_SCGLUE` adds 1 to the random seed before fine-tuning, changing its internal validation split and data order; `run_GLUE.py` does not. Hyperparameters, balancing and graph were otherwise the same | `scglue/models/__init__.py` (`finetune.random_seed += 1`), `train.py` |
| 2026-12-14 | Non-canonical outputs | 8 finished fits (S1 C1 and C2 seeds 0–2, C3 seeds 0–1) and 16 smoke runs | Kept in `outputs/runs/` and `outputs/smoke/`, not analysed. The 22 held tasks were cancelled with Pegah's approval; the 8 others had already finished (≈23 min each, 3.1 slice-hours) | Pegah's instruction | `sacct -j 10693566` |
| 2026-12-14 | PBMC inputs (replaces the PBMC data row above) | Canonical note: `GLUE/GLUE/data/dataset/` glue-ready files + `guidance.graphml.gz` | Canonical files. Modelled graph = subgraph of the canonical graph induced on the 2,000 HVGs + linked peaks | The canonical file holds the full prior (136,289 vertices, 94,313 pairs), not the 15,205 vertices stated in the note; the induced subgraph has exactly the stated structure and is identical to the thesis pipeline's `sub.graphml.gz` | `prepare_receipt_pbmc.json` |
| 2026-12-14 | PBMC raw counts | glue-ready RNA `X` (scaled, dense) vs `layers["counts"]` | `layers["counts"]` | NB likelihood needs raw counts. The layer is identical to the raw thesis file; using `X` would have been wrong. Caught by a check in `prepare.py` (job 10698965 failed on it) | `prepare_receipt_pbmc.json` (`counts_source`) |
| 2026-12-14 | `edge_weight` / `edge_sign` in `fit` | Required by the canonical note | Not passed | scglue 0.4.1 `fit` has no such parameters; it always reads the `weight` and `sign` edge attributes, so the result is equivalent | `scglue/models/data.py` `graph2triplet` |
| 2026-12-14 | PBMC rewired graph | 23 vs 21 surviving pairs | Current file: 0.156% (21/13,493); replaces the 0.170% above | Seed 0 is applied to the pairs in graph iteration order, and for the PBMC subgraph that order is not fixed between runs, so re-running `prepare.py pbmc` would give a different rewired graph. **Unused**: PBMC runs only C1–C4. SHARE-seq reads its pairs in file order and is unaffected | `prepare_receipt_pbmc.json` |
| 2026-12-14 | Canonical smoke check (job 10770119) | — | 3/3 configs passed (SHARE-seq S1 C1, SHARE-seq S2 C4, PBMC S1 C1); `config_check.json`: compliant, no problems | Pass | `config_check.json`, `results_summary_smoke.csv` |
| 2026-12-14 | Canonical grid size | Reduced (30 fits) vs full (48 fits) | **Full grid, 48 fits**, one array, `%8`, 70 min limit per job; SHARE-seq tasks first, PBMC last | Measured ≈23 min per SHARE-seq fit gives ≈19 slice-hours. The time limit caps the grid at 56 h; with ≈3.5 h already used the total stays under 60 h even in the worst case. Replaces the earlier 0.14 s/step estimate | `manifest_full.txt` |
| 2026-12-14 | STOP 2 (after SHARE-seq, before PBMC) | Wait vs continue | PBMC runs in the same array, without waiting for a review of the SHARE-seq results | The addendum turns STOP points into log entries | — |
| 2026-12-15 | Grid result (array 10771436) | — | 48/48 completed, no resubmissions, one clean commit (`baead07`); `config_check.json` regenerated from all 48 runs: compliant, no problems | Pass | `results_summary.csv`, `config_check.json` |
| 2026-12-15 | Wrong restored epoch in the run receipts | Edit receipts vs correct downstream | Receipts left as written. `summarize.py` and `check_config.py` now read the restored epoch from each stage's checkpoints; `train.py` fixed, with a regression test | scglue logs "Restoring checkpoint" twice per stage, so `train.py` stored pretrain's epoch for fine-tuning. **Logging only:** in the 4 runs checked, the final weights equal the fine-tune checkpoint exactly and differ from the pretrain one. `early_stopping_epoch` and `stages.fine-tune.restored_checkpoint_epoch` in `receipt.json` should not be used | `test_restored_epoch.py` |
| 2026-12-15 | Post-hoc diagnostic | — | Added cell-type centroid matching across modalities | FOSCTTM alone does not show whether a failed run is noisy or matched to the wrong cell types. Not pre-registered | `figures.py`, `results_diagnostics.csv` |

## Summary

**On SHARE-seq, either route is enough to align the modalities, and removing both breaks alignment.** This does not support the starting idea that the graph acts only through the graph likelihood.

- **Likelihood off, message passing on (C3):** FOSCTTM matches C1 in all three data settings.
- **Message passing off, likelihood on (C2):** FOSCTTM is close to C1 on SHARE-seq (slightly worse in S2). On PBMC, one seed of three failed completely.
- **Both off (C4):** alignment is badly degraded in all 9 runs (FOSCTTM 0.30 to 0.56).
- **Rewired graph (C5, C6):** alignment is badly degraded in all 12 runs (FOSCTTM 0.21 to 0.56), so with the likelihood on, the graph has to be the right one.

## Design

| ID | Message passing | Graph NLL | Graph |
|---|---|---|---|
| C1 | on | on | original (upstream GLUE) |
| C2 | off | on | original |
| C3 | on | off | original |
| C4 | off | off | original |
| C5 | on | on | degree-preserving rewired |
| C6 | off | on | degree-preserving rewired |

- **Message passing off:** the graph encoder uses its free vertex table directly, with no graph convolution.
- **Graph NLL off:** only the graph reconstruction term gets weight 0. The KL term on the feature embeddings is kept.
- **S1:** all training cells in both modalities, pairing hidden. **S2:** RNA from training half A, ATAC from half B.
- **Grid:** SHARE-seq C1–C6 × S1/S2 × 3 seeds (36 fits) and PBMC C1–C4 × S1 × 3 seeds (12 fits).
- **Configuration:** canonical thesis settings (`run_GLUE.py` + `config.yaml`), checked for all 48 runs in `config_check.json`.
- **Evaluation:** validation pairs only (SHARE-seq 2,901 cells, PBMC 866). **Test cells were never evaluated.**
- **Splits:** membership SHA-256 `6387be1f…` (SHARE-seq) and `63644045…` (PBMC); full values in `prepare_receipt_*.json`.
- **FOSCTTM:** 0 is perfect, 0.5 is chance, lower is better.

### Deviations from the brief and from the thesis pipeline

- PCA/LSI and all preprocessing statistics are fitted on training cells only, not on all cells.
- The repository clone is on `/scratch`, not `/project` (file quota).
- The graph-NLL diagnostic is a fixed probe set, not held-out edges: its positive pairs were in training for C1–C4.
- PBMC uses the part of the canonical graph covering the 2,000 HVGs and their linked peaks.
- PBMC ran straight after SHARE-seq, without a review pause.
- Eight earlier fits used a non-canonical fine-tuning seed. They are excluded here.

## Results

### FOSCTTM, every seed

| Data | Cond. | seed 0 | seed 1 | seed 2 | mean ± SD | per-seed difference from C1 |
|---|---|---|---|---|---|---|
| SHARE-seq S1 | C1 | 0.0557 | 0.0538 | 0.0528 | 0.0541 ± 0.0015 | — |
| SHARE-seq S1 | C2 | 0.0559 | 0.0535 | 0.0596 | 0.0564 ± 0.0031 | +0.0002, -0.0002, +0.0069 |
| SHARE-seq S1 | C3 | 0.0532 | 0.0571 | 0.0563 | 0.0555 ± 0.0021 | -0.0025, +0.0033, +0.0036 |
| SHARE-seq S1 | C4 | 0.4017 | 0.2956 | 0.5250 | 0.4075 ± 0.1148 | +0.3461, +0.2419, +0.4723 |
| SHARE-seq S1 | C5 | 0.5257 | 0.5615 | 0.3388 | 0.4753 ± 0.1196 | +0.4700, +0.5077, +0.2861 |
| SHARE-seq S1 | C6 | 0.2066 | 0.4100 | 0.4388 | 0.3518 ± 0.1266 | +0.1509, +0.3563, +0.3860 |
| SHARE-seq S2 | C1 | 0.0511 | 0.0589 | 0.0517 | 0.0539 ± 0.0044 | — |
| SHARE-seq S2 | C2 | 0.0582 | 0.0823 | 0.0604 | 0.0669 ± 0.0133 | +0.0071, +0.0233, +0.0087 |
| SHARE-seq S2 | C3 | 0.0472 | 0.0515 | 0.0514 | 0.0500 ± 0.0025 | -0.0040, -0.0074, -0.0003 |
| SHARE-seq S2 | C4 | 0.3531 | 0.3629 | 0.5331 | 0.4164 ± 0.1012 | +0.3020, +0.3040, +0.4814 |
| SHARE-seq S2 | C5 | 0.3623 | 0.3641 | 0.3825 | 0.3696 ± 0.0111 | +0.3112, +0.3052, +0.3308 |
| SHARE-seq S2 | C6 | 0.2772 | 0.3453 | 0.4884 | 0.3703 ± 0.1078 | +0.2261, +0.2864, +0.4367 |
| PBMC S1 | C1 | 0.0408 | 0.0344 | 0.0336 | 0.0363 ± 0.0039 | — |
| PBMC S1 | C2 | 0.7237 | 0.0406 | 0.0521 | 0.2721 ± 0.3912 | +0.6829, +0.0061, +0.0184 |
| PBMC S1 | C3 | 0.0390 | 0.0343 | 0.0389 | 0.0374 ± 0.0027 | -0.0018, -0.0002, +0.0053 |
| PBMC S1 | C4 | 0.5422 | 0.5138 | 0.5576 | 0.5379 ± 0.0222 | +0.5014, +0.4794, +0.5240 |

![FOSCTTM](figures/ablation2x2_foscttm.png)

### Cell-type MAP, every seed

| Data | Cond. | seed 0 | seed 1 | seed 2 | mean ± SD | per-seed difference from C1 |
|---|---|---|---|---|---|---|
| SHARE-seq S1 | C1 | 0.754 | 0.755 | 0.757 | 0.755 ± 0.001 | — |
| SHARE-seq S1 | C2 | 0.747 | 0.752 | 0.745 | 0.748 ± 0.003 | -0.007, -0.003, -0.012 |
| SHARE-seq S1 | C3 | 0.757 | 0.754 | 0.754 | 0.755 ± 0.002 | +0.002, -0.001, -0.003 |
| SHARE-seq S1 | C4 | 0.667 | 0.678 | 0.649 | 0.665 ± 0.015 | -0.087, -0.076, -0.108 |
| SHARE-seq S1 | C5 | 0.666 | 0.684 | 0.715 | 0.688 ± 0.025 | -0.088, -0.071, -0.042 |
| SHARE-seq S1 | C6 | 0.684 | 0.658 | 0.676 | 0.673 ± 0.013 | -0.071, -0.096, -0.081 |
| SHARE-seq S2 | C1 | 0.759 | 0.758 | 0.758 | 0.758 ± 0.000 | — |
| SHARE-seq S2 | C2 | 0.746 | 0.741 | 0.746 | 0.744 ± 0.003 | -0.013, -0.017, -0.012 |
| SHARE-seq S2 | C3 | 0.756 | 0.760 | 0.757 | 0.758 ± 0.002 | -0.002, +0.001, -0.001 |
| SHARE-seq S2 | C4 | 0.665 | 0.677 | 0.654 | 0.665 ± 0.012 | -0.094, -0.081, -0.104 |
| SHARE-seq S2 | C5 | 0.694 | 0.701 | 0.699 | 0.698 ± 0.004 | -0.064, -0.057, -0.059 |
| SHARE-seq S2 | C6 | 0.683 | 0.673 | 0.678 | 0.678 ± 0.005 | -0.075, -0.086, -0.081 |
| PBMC S1 | C1 | 0.883 | 0.898 | 0.892 | 0.891 ± 0.007 | — |
| PBMC S1 | C2 | 0.836 | 0.879 | 0.886 | 0.867 ± 0.027 | -0.047, -0.018, -0.007 |
| PBMC S1 | C3 | 0.884 | 0.893 | 0.888 | 0.888 ± 0.004 | +0.001, -0.005, -0.004 |
| PBMC S1 | C4 | 0.809 | 0.804 | 0.811 | 0.808 ± 0.004 | -0.074, -0.093, -0.081 |

### Neighbor conservation, every seed

| Data | Cond. | seed 0 | seed 1 | seed 2 | mean ± SD | per-seed difference from C1 |
|---|---|---|---|---|---|---|
| SHARE-seq S1 | C1 | 0.382 | 0.379 | 0.389 | 0.383 ± 0.005 | — |
| SHARE-seq S1 | C2 | 0.344 | 0.347 | 0.353 | 0.348 ± 0.005 | -0.037, -0.032, -0.036 |
| SHARE-seq S1 | C3 | 0.375 | 0.371 | 0.370 | 0.372 ± 0.003 | -0.007, -0.008, -0.019 |
| SHARE-seq S1 | C4 | 0.328 | 0.324 | 0.329 | 0.327 ± 0.003 | -0.053, -0.055, -0.060 |
| SHARE-seq S1 | C5 | 0.352 | 0.342 | 0.357 | 0.350 ± 0.007 | -0.030, -0.037, -0.033 |
| SHARE-seq S1 | C6 | 0.334 | 0.320 | 0.332 | 0.329 ± 0.007 | -0.047, -0.058, -0.057 |
| SHARE-seq S2 | C1 | 0.388 | 0.390 | 0.388 | 0.389 ± 0.001 | — |
| SHARE-seq S2 | C2 | 0.349 | 0.344 | 0.352 | 0.348 ± 0.004 | -0.039, -0.046, -0.036 |
| SHARE-seq S2 | C3 | 0.377 | 0.383 | 0.373 | 0.378 ± 0.005 | -0.010, -0.007, -0.015 |
| SHARE-seq S2 | C4 | 0.329 | 0.319 | 0.318 | 0.322 ± 0.006 | -0.059, -0.071, -0.070 |
| SHARE-seq S2 | C5 | 0.345 | 0.365 | 0.342 | 0.351 ± 0.013 | -0.043, -0.025, -0.045 |
| SHARE-seq S2 | C6 | 0.332 | 0.330 | 0.341 | 0.335 ± 0.006 | -0.056, -0.060, -0.046 |
| PBMC S1 | C1 | 0.356 | 0.380 | 0.375 | 0.370 ± 0.013 | — |
| PBMC S1 | C2 | 0.340 | 0.353 | 0.366 | 0.353 ± 0.013 | -0.016, -0.026, -0.009 |
| PBMC S1 | C3 | 0.358 | 0.365 | 0.370 | 0.364 ± 0.006 | +0.003, -0.015, -0.004 |
| PBMC S1 | C4 | 0.337 | 0.327 | 0.348 | 0.337 ± 0.010 | -0.019, -0.052, -0.027 |

C2 is below C1 in all 9 matched pairs on both metrics above. So message passing has a small but consistent benefit that FOSCTTM barely shows on SHARE-seq.

![Secondary metrics](figures/ablation2x2_secondary.png)

### Other integration metrics, mean ± SD

| Data | Cond. | NMI | cell-type ASW | modality ASW | graph connectivity | Seurat alignment |
|---|---|---|---|---|---|---|
| SHARE-seq S1 | C1 | 0.637 ± 0.016 | 0.556 ± 0.002 | 0.887 ± 0.007 | 0.940 ± 0.008 | 0.430 ± 0.037 |
| SHARE-seq S1 | C2 | 0.646 ± 0.013 | 0.556 ± 0.003 | 0.899 ± 0.012 | 0.935 ± 0.004 | 0.522 ± 0.071 |
| SHARE-seq S1 | C3 | 0.625 ± 0.010 | 0.553 ± 0.003 | 0.879 ± 0.013 | 0.940 ± 0.002 | 0.385 ± 0.060 |
| SHARE-seq S1 | C4 | 0.505 ± 0.013 | 0.504 ± 0.012 | 0.657 ± 0.022 | 0.695 ± 0.011 | 0.472 ± 0.030 |
| SHARE-seq S1 | C5 | 0.511 ± 0.022 | 0.491 ± 0.011 | 0.621 ± 0.031 | 0.659 ± 0.046 | 0.329 ± 0.059 |
| SHARE-seq S1 | C6 | 0.512 ± 0.021 | 0.502 ± 0.013 | 0.638 ± 0.040 | 0.696 ± 0.067 | 0.415 ± 0.049 |
| SHARE-seq S2 | C1 | 0.634 ± 0.010 | 0.555 ± 0.001 | 0.878 ± 0.010 | 0.938 ± 0.002 | 0.409 ± 0.028 |
| SHARE-seq S2 | C2 | 0.626 ± 0.012 | 0.552 ± 0.001 | 0.886 ± 0.002 | 0.933 ± 0.004 | 0.479 ± 0.007 |
| SHARE-seq S2 | C3 | 0.619 ± 0.008 | 0.554 ± 0.002 | 0.868 ± 0.006 | 0.939 ± 0.001 | 0.343 ± 0.025 |
| SHARE-seq S2 | C4 | 0.500 ± 0.022 | 0.498 ± 0.013 | 0.656 ± 0.050 | 0.744 ± 0.056 | 0.464 ± 0.028 |
| SHARE-seq S2 | C5 | 0.529 ± 0.002 | 0.499 ± 0.000 | 0.654 ± 0.008 | 0.751 ± 0.002 | 0.318 ± 0.016 |
| SHARE-seq S2 | C6 | 0.516 ± 0.015 | 0.497 ± 0.008 | 0.648 ± 0.028 | 0.736 ± 0.030 | 0.385 ± 0.021 |
| PBMC S1 | C1 | 0.784 ± 0.013 | 0.616 ± 0.003 | 0.809 ± 0.014 | 0.982 ± 0.008 | 0.295 ± 0.028 |
| PBMC S1 | C2 | 0.733 ± 0.081 | 0.577 ± 0.063 | 0.639 ± 0.270 | 0.827 ± 0.263 | 0.283 ± 0.059 |
| PBMC S1 | C3 | 0.835 ± 0.003 | 0.609 ± 0.001 | 0.820 ± 0.008 | 0.980 ± 0.014 | 0.414 ± 0.034 |
| PBMC S1 | C4 | 0.580 ± 0.017 | 0.505 ± 0.005 | 0.453 ± 0.002 | 0.535 ± 0.017 | 0.337 ± 0.014 |

Seurat alignment only measures how well the modalities mix. It can be high when the wrong cell types are mixed (compare C4 with C1), so it should not be read alone. Per-seed values and differences for every metric are in `results_summary.csv` and `results_deltas_vs_C1.csv`.

### Graph probe, mean ± SD

| Data | Cond. | NLL, positive pairs | NLL, non-pairs | AUROC |
|---|---|---|---|---|
| SHARE-seq S1 | C1 | 0.048 ± 0.001 | 0.752 ± 0.003 | 0.999 ± 0.000 |
| SHARE-seq S1 | C2 | 0.072 ± 0.002 | 0.762 ± 0.004 | 0.998 ± 0.000 |
| SHARE-seq S1 | C3 | 0.020 ± 0.014 | 5.211 ± 2.086 | 0.763 ± 0.021 |
| SHARE-seq S1 | C4 | 0.278 ± 0.031 | 4.494 ± 1.635 | 0.401 ± 0.054 |
| SHARE-seq S1 | C5 | 0.751 ± 0.017 | 0.755 ± 0.004 | 0.501 ± 0.014 |
| SHARE-seq S1 | C6 | 0.731 ± 0.036 | 0.767 ± 0.001 | 0.528 ± 0.026 |
| SHARE-seq S2 | C1 | 0.047 ± 0.001 | 0.749 ± 0.001 | 1.000 ± 0.000 |
| SHARE-seq S2 | C2 | 0.075 ± 0.001 | 0.760 ± 0.002 | 0.998 ± 0.000 |
| SHARE-seq S2 | C3 | 0.035 ± 0.009 | 5.590 ± 0.311 | 0.757 ± 0.002 |
| SHARE-seq S2 | C4 | 0.274 ± 0.069 | 6.584 ± 0.490 | 0.363 ± 0.025 |
| SHARE-seq S2 | C5 | 0.733 ± 0.001 | 0.750 ± 0.001 | 0.511 ± 0.001 |
| SHARE-seq S2 | C6 | 0.726 ± 0.028 | 0.766 ± 0.002 | 0.528 ± 0.021 |
| PBMC S1 | C1 | 0.116 ± 0.003 | 0.783 ± 0.008 | 0.978 ± 0.004 |
| PBMC S1 | C2 | 0.144 ± 0.021 | 0.806 ± 0.008 | 0.957 ± 0.017 |
| PBMC S1 | C3 | 0.609 ± 0.421 | 6.775 ± 2.575 | 0.651 ± 0.022 |
| PBMC S1 | C4 | 0.812 ± 0.388 | 12.406 ± 2.520 | 0.370 ± 0.008 |

The probe always scores pairs from the **original** graph. With the likelihood off, the embeddings are never trained to reconstruct edges, so C3 and C4 NLL values are not calibrated; AUROC is the fairer comparison. C3 stays above chance (0.5) and C4 does not. Graph convolution averages linked vertices, so some edge signal in C3 is expected.

### C1 vs C2: convergence and alignment loss

| Data | Cond. | pretrain epochs | pretrain epoch where graph NLL is within 1% of its minimum | fine-tune epochs | fine-tune restored epoch | fine-tune discriminator loss, mean | same, last 5 epochs | final graph NLL |
|---|---|---|---|---|---|---|---|---|
| SHARE-seq S1 | C1 | 27, 38, 24 | 13, 14, 11 | 27, 38, 24 | 25, 32, 22 | 0.7001, 0.7012, 0.6844 | 0.6976, 0.6989, 0.6840 | 0.398, 0.400, 0.400 |
| SHARE-seq S1 | C2 | 27, 38, 24 | 15, 18, 11 | 27, 38, 24 | 25, 32, 22 | 0.6900, 0.6947, 0.6858 | 0.6885, 0.6946, 0.6854 | 0.413, 0.412, 0.413 |
| SHARE-seq S2 | C1 | 40, 52, 51 | 21, 23, 23 | 59, 52, 51 | 54, 49, 43 | 0.6940, 0.7005, 0.6910 | 0.6915, 0.6957, 0.6895 | 0.399, 0.397, 0.398 |
| SHARE-seq S2 | C2 | 40, 52, 38 | 21, 23, 21 | 59, 52, 51 | 54, 49, 43 | 0.6919, 0.6949, 0.6850 | 0.6890, 0.6909, 0.6833 | 0.415, 0.414, 0.414 |
| PBMC S1 | C1 | 58, 90, 105 | 32, 43, 58 | 122, 90, 105 | 103, 75, 86 | 0.6821, 0.6773, 0.6845 | 0.6810, 0.6779, 0.6839 | 0.451, 0.447, 0.445 |
| PBMC S1 | C2 | 58, 90, 105 | 36, 43, 65 | 122, 90, 105 | 103, 75, 86 | 0.7048, 0.6963, 0.6923 | 0.7000, 0.6932, 0.6950 | 0.464, 0.451, 0.450 |

Values are for seeds 0, 1, 2.

- **Stopping epochs cannot separate C1 from C2.** They are nearly the same for a given seed because runs with the same seed share the internal validation split and data order. In SHARE-seq S1 seed 0, epoch-to-epoch changes in validation RNA loss correlate at 0.98 between C1 and C2.
- **Graph NLL:** C2 ends higher than C1 in all 9 pairs. C2 gets within 1% of its own minimum at a similar epoch, 0–7 epochs later (2 earlier in one pair).
- **Alignment loss:** both stay within about 0.02 of ln 2 (0.693), the value for a discriminator that cannot tell the modalities apart. C2's mean is lower than C1's in 5 of 6 SHARE-seq pairs and higher in all 3 PBMC pairs, so there is no effect that holds across datasets.

![C1 vs C2 curves](figures/ablation2x2_c1_vs_c2_curves.png)

### Early stopping, all conditions

| Data | Cond. | pretrain restored/run (seeds 0, 1, 2) | fine-tune restored/run |
|---|---|---|---|
| SHARE-seq S1 | C1 | 25/27, 32/38, 22/24 | 25/27, 32/38, 22/24 |
| SHARE-seq S1 | C2 | 25/27, 32/38, 22/24 | 25/27, 32/38, 22/24 |
| SHARE-seq S1 | C3 | 25/27, 32/38, 22/24 | 25/27, 32/38, 22/24 |
| SHARE-seq S1 | C4 | 25/27, 32/38, 22/24 | 25/27, 32/38, 22/24 |
| SHARE-seq S1 | C5 | 35/35, 32/38, 22/24 | 25/27, 32/38, 22/24 |
| SHARE-seq S1 | C6 | 25/27, 32/38, 22/24 | 25/27, 32/38, 22/24 |
| SHARE-seq S2 | C1 | 36/40, 49/52, 43/51 | 54/59, 49/52, 43/51 |
| SHARE-seq S2 | C2 | 36/40, 49/52, 34/38 | 54/59, 49/52, 43/51 |
| SHARE-seq S2 | C3 | 36/40, 30/32, 43/51 | 54/59, 49/52, 43/51 |
| SHARE-seq S2 | C4 | 36/40, 31/32, 34/38 | 54/59, 49/52, 43/51 |
| SHARE-seq S2 | C5 | 36/40, 49/52, 43/51 | 54/59, 49/52, 43/51 |
| SHARE-seq S2 | C6 | 36/40, 49/52, 34/38 | 54/59, 49/52, 43/51 |
| PBMC S1 | C1 | 58/58, 75/90, 86/105 | 103/122, 75/90, 86/105 |
| PBMC S1 | C2 | 58/58, 75/90, 86/105 | 103/122, 75/90, 86/105 |
| PBMC S1 | C3 | 58/58, 75/90, 86/105 | 103/122, 75/90, 86/105 |
| PBMC S1 | C4 | 58/58, 75/90, 81/81 | 103/122, 75/90, 86/105 |

### Are failed runs noisy, or matched to the wrong cell types? (post hoc)

For each cell type with at least 10 validation cells, this asks whether its nearest ATAC centroid is the same type.

| Data | Cond. | cell types matched (share of cells), seeds 0, 1, 2 |
|---|---|---|
| SHARE-seq S1 | C1 | 21/21 (100%), 21/21 (100%), 21/21 (100%) |
| SHARE-seq S1 | C2 | 21/21 (100%), 21/21 (100%), 21/21 (100%) |
| SHARE-seq S1 | C3 | 21/21 (100%), 21/21 (100%), 21/21 (100%) |
| SHARE-seq S1 | C4 | 4/21 (20%), 6/21 (43%), 3/21 (8%) |
| SHARE-seq S1 | C5 | 0/21 (0%), 1/21 (3%), 2/21 (6%) |
| SHARE-seq S1 | C6 | 8/21 (73%), 0/21 (0%), 2/21 (11%) |
| SHARE-seq S2 | C1 | 21/21 (100%), 21/21 (100%), 21/21 (100%) |
| SHARE-seq S2 | C2 | 21/21 (100%), 20/21 (88%), 20/21 (88%) |
| SHARE-seq S2 | C3 | 21/21 (100%), 21/21 (100%), 21/21 (100%) |
| SHARE-seq S2 | C4 | 4/21 (28%), 6/21 (44%), 1/21 (1%) |
| SHARE-seq S2 | C5 | 5/21 (26%), 3/21 (26%), 4/21 (22%) |
| SHARE-seq S2 | C6 | 1/21 (6%), 3/21 (28%), 1/21 (4%) |
| PBMC S1 | C1 | 15/16 (99%), 16/16 (100%), 15/16 (99%) |
| PBMC S1 | C2 | 1/16 (1%), 16/16 (100%), 15/16 (99%) |
| PBMC S1 | C3 | 15/16 (99%), 16/16 (100%), 15/16 (99%) |
| PBMC S1 | C4 | 1/16 (1%), 1/16 (5%), 1/16 (2%) |

The degraded runs (C4, C5, C6 and PBMC C2 seed 0) mostly pair the wrong cell types. The mildest is SHARE-seq S1 C6 seed 0, where types covering 73% of cells still match. In PBMC C2 seed 0, for example, CD14 monocytes map onto CD8 naive T cells, and NK cells onto memory B cells. The discriminator loss looks normal in that run, so **it cannot be used to detect this failure**.

## Verdicts on the pre-registered predictions

No numerical threshold for "within seed noise" was set in advance, so each verdict gives the numbers behind it. With 3 seeds there are no p-values.

| Prediction | Verdict | Evidence |
|---|---|---|
| C2 ≈ C1 on integration, within seed noise | **Not supported as stated** | SHARE-seq S1 FOSCTTM fits (differences +0.0002, −0.0002, +0.0069). S2 is worse in all 3 seeds (mean +0.013, C1 SD 0.004). PBMC has one complete failure (0.724) and two slightly worse seeds. MAP and neighbor conservation are lower in all 9 pairs |
| C3 clearly worse than C1 | **Not supported** | FOSCTTM differences run from −0.007 to +0.005 across all 9 pairs. Neighbor conservation is slightly lower on SHARE-seq (−0.007 to −0.019) |
| C4 clearly worse than C1 | **Supported** | FOSCTTM is higher in all 9 pairs, by 0.24 to 0.52 |
| C5 and C6 worst, or close to C3 | **Partly supported** | Both are far worse than C1 in all 12 pairs (+0.15 to +0.51). They overlap with C4, so "worst" is inconclusive. They are not close to C3, because C3 did not fail |
| S2 harder than S1 overall | **Not supported** | C1 means are 0.054 in both settings, and C3 is slightly better in S2 (0.055 vs 0.050). C2 is worse in S2 (0.056 vs 0.067), but the gap is smaller than its S2 seed SD (0.013). C4–C6 are too variable to compare |

### C3 ≈ C1 in S1: is the paired split responsible?

The brief asked for this case to be highlighted. The concern was that in S1 both modalities contain the same cells, so matching distributions alone might find the right overlay. Two results argue against that:

1. C3 also matches C1 in S2, where the two modalities share no training cells.
2. C4 has the same S1 advantage and the same distribution matching, and it fails.

So C3's success depends on message passing over the graph. A plausible mechanism is that graph convolution makes linked genes and peaks share parameters. Their embeddings are then tied together through the RNA and ATAC reconstruction losses, even without a graph likelihood. This experiment does not test that mechanism directly.

## Limitations

- **Missing condition:** message passing on a rewired graph with the likelihood off was not in the design. C5 shows that a wrong graph fails when both routes use it, but whether C3 needs the *correct* graph is untested.
- **PBMC C2:** one failure in 3 seeds shows that it can happen, not how often.
- **One rewired graph:** C5 and C6 use a single rewiring (graph seed 0), so variation between rewirings is not measured.
- **S2 changes two things:** cells are disjoint, and there are half as many per modality.
- **Defaults only:** other values of `lam_graph` or `lam_align` could change the balance between the two routes.

## Compute and provenance

- **GPU use:** 13.8 MIG slice-hours for the grid, 3.0 for the earlier non-canonical array and 0.35 for smoke checks. That is **17.2 of the 60 budgeted GPU-hours**, counting each 1g.10gb slice as a full GPU.
- **Training code:** every canonical run used commit `baead07` with a clean tree.
- **Tests:** 14 passed on the final code.
- **Environment:** `thesis_exp/ablation2x2/requirements.txt` and `slurm/job_env.sh`; module list in `outputs/module_list.txt`.
- **Reproduce the tables and figures:** run `summarize.py`, `check_config.py <run dirs>`, then `figures.py`.
- **Storage:** run outputs are only on `/scratch`, which is purged periodically and not backed up.
