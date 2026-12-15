# Agent 4: pair-precision sweep (`pairprecision`)

Branch `exp/pair-precision-sweep` (from `origin/master` 5a30146, upstream scglue 0.4.1).
Code: `thesis_exp/pairprecision/`; tests: `tests/thesis_exp/pairprecision/`.
Large outputs: `/scratch/paa40/glue_thesis_exp/pairprecision/outputs/` (runs, models, embeddings, logs, figures).

## Decisions log

| Date | Item | Options found | Choice | Reason | Evidence |
|---|---|---|---|---|---|
| 2026-12-14 | Branch name | `git ls-remote --heads origin exp/pair-precision-sweep` empty | `exp/pair-precision-sweep` from `origin/master` | Free; upstream tracking removed so no push can target `master` | `git ls-remote` |
| 2026-12-14 | Storage | Initial clone at `/project/.../GlUE_Exp/pairprecision`; then the instruction that `/project` is at its file quota | Moved to `/scratch/paa40/glue_thesis_exp/pairprecision/{repo,venv,outputs}`; **deleted** my own `/project/6001426/paa40/GlUE_Exp/pairprecision` (clone + venv, 29,242 files, no commits) after the scratch setup worked | Pegah's storage update | `rm -rf` of that path only; other agents' dirs (e.g. `GlUE_Exp/heldout`) untouched |
| 2026-12-14 | SHARE-seq data | (a) `GlUE_Exp/GLUE/evaluation/shareseq_ma2020/data/{rna,atac}_prepared.h5ad` + `guidance.graphml.gz`; (b) the thesis Experiment-J held-out cohort `/scratch/paa40/gated_frozen_gate_training/inputs/shareseq_heldout/{rna,atac}.h5ad` built from (a); (c) raw `GlUE_Exp/GLUE/data/dataset/Ma-2020-*.h5ad` | **Superseded by the canonical-configuration audit below: final runs use (a).** Initially: (b) for counts and representations, graph from (a) | (b) is derived from (a) (sha256 recorded in its `DATASET.json`) and its PCA/LSI are **fit on training cells only**, so there is no test or validation leakage into `X_pca`/`X_lsi`. Verified: 32,231 cells per modality, 2,000 HVG genes, 45,464 HV peaks; graph: 47,464 vertices, 91,300 directed non-self edges, 45,650 unique pairs, 47,464 self-loops (all exact). | `data.py:verify_graph`, `DATASET.json`; graph sha256 `4eb79675…5637` |
| 2026-12-14 | Split | Thesis held-out split (Experiment J, seed 8036221) at `.../shareseq_heldout/evaluation_only/cells.csv.gz`; also confirmed by Pegah's shared findings | Used as-is; copied to `thesis_exp/pairprecision/split_shareseq.csv.gz` | Counts 26,107 / 2,901 / 3,223 verified; IDs map 1:1 to the h5ad model IDs and partitions agree | file sha256 `dd35071600609a02c40306b93315e920ae13acad35f056b564f68da06e5dc24b` (gz bytes; identical to the thesis file and to `DATASET.json["evaluation_only"]`); uncompressed sha256 `662f6c56…48ab` |
| 2026-12-14 | Cell-type label | `cell_type` in `*_prepared.h5ad`; `rna_cell_type`/`atac_cell_type` in split CSV (identical for all cells, 22 types); thesis `evaluate_one.py` uses `--cell-type cell_type` | `rna_cell_type` from the split CSV (= `cell_type`) | Thesis key; used only for evaluation, P-type and diagnostics | `evaluation/shareseq_ma2020/scripts/evaluate_one.py:42` on the release-candidate branch |
| 2026-12-14 | PBMC | Not part of this task's S1/S2 settings | Not run | Task specifies SHARE-seq settings only; budget better spent on the 45 SHARE-seq fits | — |
| 2026-12-14 | Python env | Thesis used a conda env (py3.8, torch 1.10); cluster policy forbids conda | Wheelhouse venv: `StdEnv/2023 python/3.11 scipy-stack/2024b bedtools/2.31.0 igraph/0.10.13`; torch 2.5.1, anndata 0.11.4, scanpy 1.11.5, numpy 2.1.1; scglue installed editable from this clone. Jobs build the venv in `$SLURM_TMPDIR` (`build_venv.sh`). | torch pinned < 2.6 because upstream `plugins.py` calls `torch.load` without `weights_only=False` (2.6 changed the default) | `requirements.txt`, `outputs/pip_freeze_job.txt`, `outputs/module_list_job.txt` |
| 2026-12-14 | Slurm | `sacctmgr`: `def-chauvec_cpu`, `def-chauvec_gpu`; recent successful thesis jobs (M7, array 10487415) used `--account=def-chauvec_gpu --gres=gpu:nvidia_h100_80gb_hbm3_1g.10gb:1 --cpus-per-task=4 --mem=20G`, ~30 min each | Same header with `--mem=24G`, `--time=03:00:00` | Copied from successful jobs; the 1g.10gb MIG slice suits this model size | `slurm/run_array.sbatch`, `sacct -j 10487415` |
| 2026-12-14 | Push | HTTPS: no credentials; SSH: `Permission denied (publickey)` | **Commits kept local** in `/scratch/paa40/glue_thesis_exp/pairprecision/repo` | Brief rule 6 | `git push` output |
| 2026-12-14 | Commit identity | No git identity configured; Pegah's commits on the repo use `Pegah Aryadoost <156863107+PegahAdt@users.noreply.github.com>` | Set repo-local `user.name`/`user.email` to that | Matches the repository's existing authorship | `git log origin/integration/thesis-release-candidate` |
| 2026-12-14 | Upstream `.gitignore` | Ignores `*.json`, `*.csv*` | Force-add only the small committed artifacts (split, configs, summaries) | They are required deliverables (< 1 MB each) | — |
| 2026-12-14 | `scglue/` changes | — | **None** | Upstream paired mode already does everything needed; no default-equivalence test is therefore required | — |
| 2026-12-14 | Partial pairing via `obs_names` | Upstream `AnnDataset` takes the union of `obs_names` (with `use_obs_names=True`) as the view, fills missing modalities with random cells, and sets `pmsk=False` for them; cross and cosine losses are masked by `pmsk` | Works as needed; every paired run asserts it at runtime | Unit test `test_upstream_partial_pairing_via_obs_names` and per-run `partial_pairing_check` in `receipt.json` (view size = n_RNA + n_ATAC − n_pairs, rows with both modalities = n_pairs, paired rows share the name) | `run.py:check_partial_pairing` |

| 2026-12-14 | Smoke test, 1st attempt (job 10623101) | Failed at evaluation: `scglue.metrics` is not imported by `scglue/__init__` | Added `import scglue.metrics` (commit 3666339); tested evaluation on the saved smoke embeddings; resubmitted | — | `outputs/logs/pp_smoke_10623101.out` |
| 2026-12-14 | Smoke test, STOP point 1 (job 10624401) | All 15 smoke runs (S1: 10 arms, S2: 5 arms; seed 0; 2,000 training cells; 3 epochs per phase) completed, ~2.2 min each on an H100 MIG 1g.10gb | **Partial pairing via `obs_names` confirmed** in every paired run (`partial_pairing_check.pass = true`). Diagnostics as designed: P-exact exact=1.0; P-k10/50/200 exact≈0 with same-type 0.78/0.77/0.46; P-type same-type=1.0; P-random same-type 0.12. Leiden arms made only 5–21 pairs because the 3-epoch U never reaches alignment (burn-in 143 epochs), so clusters are modality-pure; expected for smoke only, and Leiden coverage in the full runs is reported as a diagnostic. Continued. | Brief STOP point turned into a log entry (addendum §5) | `thesis_exp/pairprecision/results_summary_smoke.csv`, `outputs/runs/*_smoke/receipt.json` |
| 2026-12-14 | Env hardening | The edgecontrib agent found that numba's omp layer segfaults in LAPACK SVD on StdEnv/2023 | `NUMBA_THREADING_LAYER=workqueue` in `env.sh` | Prevent crashes in the full grid | `env.sh` |
| 2026-12-14 | Budget, STOP points 2 and 3 | 45 fits (S1 30 + S2 15). Upstream caps each phase at 48/lr = 24,000 iterations; smoke ran ~50 ms/iteration including loader overhead → ≤ ~20 min per phase, ≤ ~50 min per fit including venv build and evaluation | Estimate ≤ 38 GPU-hours (each MIG 1g.10gb slice-hour counted as a full GPU-hour) < 60 budget → **full grid launched without reduction**. Staged as S1_U+S2_U (6 tasks) → S1_P (27, `%8`) → S2_P (12, `%8`), keeping ≤ 8 tasks running. The optional λ=0.1 sensitivity check is **not** launched (brief: ask first). | Addendum §4 | `slurm/submit.sh`, `outputs/submitted_jobs.txt` |
| 2026-12-14 | **Canonical-configuration audit** (Pegah's "Canonical GLUE configuration" instruction) | Compared my pipeline with upstream `evaluation/workflow/scripts/run_GLUE.py` + `evaluation/config/config.yaml` on master | **Graph:** canonical file, unchanged (weights all 1, signs all +1) ✔. **Hyperparameters:** identical, `lam_align = 0.05` ✔. **Two stages + balancing:** ran ✔, **but** `scglue.models.fit_SCGLUE` sets `finetune.random_seed += 1`, while `run_GLUE.py` keeps the same seed ✘. **Inputs/preprocessing:** the Experiment-J held-out cohort normalizes RNA by totals over the 2,000 graph genes rather than all genes, and uses a custom TF-IDF/LSI rather than `scglue.data.lsi` ✘. Conclusion: all runs so far (6 U fits, 8 S1 paired fits, all smoke runs) are **non-canonical**. | Instruction §5–6 | `git show origin/master:evaluation/workflow/scripts/run_GLUE.py`; `/home/paa40/glue_thesis_release_candidate/evaluation/gated_frozen_gate_training/preprocessing.py` |
| 2026-12-14 | Non-canonical jobs | 8 S1 paired tasks running; 19 S1 + 12 S2 paired tasks queued (arrays 10684569, 10684570) | `scontrol hold` on both arrays: the queued tasks cannot start, and the running 8 finish. **Not cancelled:** cluster policy requires confirmation before `scancel`, so Pegah should decide whether to `scancel 10684569 10684570` or leave them held. Finished non-canonical runs stay in `outputs/runs/` and are reported only as a labelled sensitivity analysis (`results_summary_legacy_noncanonical.csv`). | Instruction §5 ("fix before running anything further"), §6 | `squeue` reason `JobHeldUser` |
| 2026-12-14 | Fix: preprocessing | — | `canonical_prep.py` reproduces `run_GLUE.py` from `rna_prepared.h5ad` / `atac_prepared.h5ad` (the files next to the canonical graph), **fit on training cells only**, then projects validation cells; test cells are dropped on load. RNA: `normalize_total` (target = median training total over all genes) → HVG (2,000 = graph genes) → log1p → scale (training mean/SD, clip at +10, as scanpy 1.8.2 in the thesis env) → PCA 100 (`svd_solver="auto"`, `random_state=0`). ATAC: `highly_variable` = graph node; the `scglue.data.lsi` algorithm (Seurat TF-IDF, l1, log1p ×1e4, randomized SVD with n_iter=15 and random_state=0, per-cell standardization), with IDF and SVD fit on training cells. | Canonical §3 | `outputs/inputs/canonical_prep.json` |
| 2026-12-14 | Fix: training | — | `run.py:train_canonical` reproduces the `run_GLUE.py` code path line by line (pretrain with `align_burnin=inf, safe_burnin=False` → save/load → encode → `estimate_balancing_weight(resolution=1, cutoff=.5, power=4)` → `use_dsc_weight="balancing_weight"` → new model with the **same seed** → `adopt_pretrained_model` → same compile → fit). Paired arms swap in `PairedSCGLUEModel` (task-required). `edge_weight=`/`edge_sign=` are not passed because scglue 0.4.1 `fit` has no such keywords; it reads the same `weight`/`sign` attributes. Canonical results go to `outputs/runs_canonical/`. | Canonical §4 | `run.py`, `config_check.json` |
| 2026-12-14 | Budget after rerun | Non-canonical runs ≈ 14 fits × ~0.33 h ≈ 5 GPU-h already spent; canonical grid 45 fits × ~0.35 h ≈ 16 GPU-h plus a smoke run | Total ≈ 22 GPU-h < 60 → full canonical grid, no reduction | Addendum §4 | — |

## Design

- **Training data:** training-partition cells only (26,107). S1 uses the same cells in both modalities. S2 sorts the training IDs, permutes them with `default_rng(0)` and splits them into halves: A = 13,053 RNA-only cells, B = 13,054 ATAC-only cells.
- **Model:** the exact `run_GLUE.py` two-stage procedure (pretrain → balancing weights → fine-tune, same seed in both stages). Inputs from `canonical_prep.py`. NB likelihood, HVG features, `X_pca` (RNA) / `X_lsi` (ATAC), latent 50, h_depth 2, h_dim 256, dropout 0.2, lam_graph 0.02, lam_align 0.05, lr 2e-3, neg_samples 10, val_split 0.1 (internal early stopping on training cells), batch 128; balancing with resolution 1, cutoff 0.5, power 4. These are all upstream 0.4.1 defaults and match the thesis `hyperparameters.yaml`.
- **U:** `SCGLUEModel`, random UUIDs, no `use_obs_names`. **P-arms:** `PairedSCGLUEModel` with upstream defaults `lam_joint_cross = lam_real_cross = lam_cos = 0.02`. Paired cells share the name `pairNNNNNN`, unpaired cells keep `<barcode>_RNA` / `<barcode>_ATAC`, and both modalities use `use_obs_names=True`.
- **Pairing RNG:** `default_rng([seed, crc32(arm)])`, so it is deterministic per (arm, seed).
  - Coarsened oracle: `KMeans(n_clusters=round(N/k), n_init=1, random_state=seed)` on the first 50 components of the training-fit `X_pca`, which equal a 50-PC PCA fit on training cells. Partners are drawn with a uniform derangement within each group; singleton groups stay exact, and the fraction is logged.
  - P-type and P-random: derangements within cell type and across all training cells respectively.
  - S2 P-random: min(|A|, |B|) random one-to-one pairs between A and B.
  - Leiden: scanpy `neighbors(n_neighbors=15)` and `leiden(flavor="igraph", n_iterations=2, random_state=seed)` on the U embedding of the same seed and setting, using the training cells of both modalities. Within each cluster, min(n_RNA, n_ATAC) random one-to-one pairs.
- **Diagnostics** (truth used only here): fraction exact, fraction same type, coverage = 2·n_pairs/(n_RNA + n_ATAC), and mean U-latent distance from the assigned ATAC partner to the true ATAC partner. The U model also encodes every training-partition cell, so the distance is defined in S2 too. Also logged: RNA-to-partner distance and a random-partner reference distance.
- **Evaluation:** the 8 upstream metrics on the 2,901 validation cells of both modalities, mirroring the thesis `cell_integration.py`. Unimodal reps for neighbor conservation are the training-fit `X_pca`/`X_lsi`. Test cells are never encoded or evaluated.
- **Recovered fraction** = (FOS_U − FOS_arm)/(FOS_U − FOS_P-exact), per seed, within S1. S2 has no P-exact arm, so for S2 only per-seed Δ vs U is reported.

## Results (canonical runs, 2,901 validation cells)

All 45 fits completed on commit `cce4d95` with a clean tree. Every receipt was checked for seed, stages, λ values, model class, pairing check and training-cell counts; none failed. Every phase stopped before its epoch cap. `config_check.json`: `compliant: true`.

### S1, shared cells

| Arm | FOSCTTM s0 / s1 / s2 | mean ± SD | Δ vs U s0 / s1 / s2 | MAP s0 / s1 / s2 | mean ± SD | Δ vs U s0 / s1 / s2 | Recovered fraction s0 / s1 / s2 | mean ± SD |
|---|---|---|---|---|---|---|---|---|
| U | 0.0475 / 0.0507 / 0.0542 | 0.0508 ± 0.0034 | — | 0.7561 / 0.7593 / 0.7577 | 0.7577 ± 0.0016 | — | — | — |
| P-exact | 0.0286 / 0.0257 / 0.0269 | 0.0271 ± 0.0015 | -0.0189 / -0.0250 / -0.0274 | 0.7896 / 0.7913 / 0.7914 | 0.7908 ± 0.0010 | +0.0335 / +0.0321 / +0.0338 | — | — |
| P-k10 | 0.0298 / 0.0289 / 0.0291 | 0.0293 ± 0.0005 | -0.0177 / -0.0218 / -0.0252 | 0.7885 / 0.7852 / 0.7894 | 0.7877 ± 0.0022 | +0.0324 / +0.0260 / +0.0318 | 0.94 / 0.87 / 0.92 | 0.91 ± 0.03 |
| P-k50 | 0.0299 / 0.0298 / 0.0300 | 0.0299 ± 0.0001 | -0.0176 / -0.0209 / -0.0243 | 0.7886 / 0.7904 / 0.7901 | 0.7897 ± 0.0010 | +0.0325 / +0.0312 / +0.0325 | 0.93 / 0.84 / 0.89 | 0.89 ± 0.05 |
| P-k200 | 0.0312 / 0.0293 / 0.0298 | 0.0301 ± 0.0010 | -0.0164 / -0.0214 / -0.0244 | 0.7862 / 0.7883 / 0.7906 | 0.7884 ± 0.0022 | +0.0302 / +0.0291 / +0.0330 | 0.87 / 0.86 / 0.89 | 0.87 ± 0.02 |
| P-type | 0.0378 / 0.0410 / 0.0387 | 0.0392 ± 0.0017 | -0.0097 / -0.0097 / -0.0155 | 0.7915 / 0.7885 / 0.7908 | 0.7903 ± 0.0016 | +0.0355 / +0.0293 / +0.0332 | 0.51 / 0.39 / 0.57 | 0.49 ± 0.09 |
| P-leiden-2 | 0.0399 / 0.0381 / 0.0382 | 0.0387 ± 0.0010 | -0.0076 / -0.0126 / -0.0161 | 0.7794 / 0.7843 / 0.7810 | 0.7815 ± 0.0025 | +0.0233 / +0.0250 / +0.0233 | 0.40 / 0.51 / 0.59 | 0.50 ± 0.09 |
| P-leiden-1 | 0.0388 / 0.0376 / 0.0370 | 0.0378 ± 0.0009 | -0.0087 / -0.0131 / -0.0172 | 0.7808 / 0.7752 / 0.7801 | 0.7787 ± 0.0031 | +0.0248 / +0.0160 / +0.0225 | 0.46 / 0.53 / 0.63 | 0.54 ± 0.08 |
| P-leiden-0.5 | 0.0415 / 0.0399 / 0.0400 | 0.0404 ± 0.0009 | -0.0061 / -0.0109 / -0.0143 | 0.7664 / 0.7749 / 0.7741 | 0.7718 ± 0.0047 | +0.0103 / +0.0156 / +0.0165 | 0.32 / 0.43 / 0.52 | 0.43 ± 0.10 |
| P-random | 0.0621 / 0.0634 / 0.0646 | 0.0634 ± 0.0012 | +0.0146 / +0.0127 / +0.0103 | 0.7439 / 0.7292 / 0.7389 | 0.7373 ± 0.0075 | -0.0122 / -0.0301 / -0.0188 | -0.77 / -0.51 / -0.38 | -0.55 ± 0.20 |

### S2, disjoint cells

| Arm | FOSCTTM s0 / s1 / s2 | mean ± SD | Δ vs U s0 / s1 / s2 | MAP s0 / s1 / s2 | mean ± SD | Δ vs U s0 / s1 / s2 |
|---|---|---|---|---|---|---|
| U | 0.0548 / 0.0528 / 0.0508 | 0.0528 ± 0.0020 | — | 0.7556 / 0.7588 / 0.7596 | 0.7580 ± 0.0021 | — |
| P-leiden-2 | 0.0367 / 0.0366 / 0.0400 | 0.0377 ± 0.0019 | -0.0181 / -0.0162 / -0.0109 | 0.7761 / 0.7807 / 0.7760 | 0.7776 ± 0.0027 | +0.0205 / +0.0219 / +0.0164 |
| P-leiden-1 | 0.0385 / 0.0370 / 0.0414 | 0.0389 ± 0.0023 | -0.0163 / -0.0158 / -0.0094 | 0.7721 / 0.7766 / 0.7760 | 0.7749 ± 0.0024 | +0.0165 / +0.0178 / +0.0164 |
| P-leiden-0.5 | 0.0424 / 0.0426 / 0.0412 | 0.0421 ± 0.0008 | -0.0124 / -0.0101 / -0.0097 | 0.7673 / 0.7696 / 0.7705 | 0.7691 ± 0.0016 | +0.0117 / +0.0107 / +0.0110 |
| P-random | 0.0685 / 0.0662 / 0.0576 | 0.0641 ± 0.0057 | +0.0137 / +0.0134 / +0.0068 | 0.7285 / 0.7304 / 0.7343 | 0.7311 ± 0.0030 | -0.0271 / -0.0284 / -0.0252 |

### The other six metrics (mean ± SD, 3 seeds; per-seed values in `results_summary.csv`)

| Setting | Arm | NMI | Cell-type ASW | Omics ASW | Graph conn. | Neighbor cons. | SAS |
|---|---|---|---|---|---|---|---|
| S1 | U | 0.623 ± 0.005 | 0.557 ± 0.000 | 0.888 ± 0.012 | 0.944 ± 0.001 | 0.387 ± 0.005 | 0.418 ± 0.037 |
| S1 | P-exact | 0.669 ± 0.002 | 0.575 ± 0.001 | 0.919 ± 0.005 | 0.943 ± 0.002 | 0.381 ± 0.003 | 0.563 ± 0.043 |
| S1 | P-k10 | 0.672 ± 0.004 | 0.578 ± 0.001 | 0.916 ± 0.004 | 0.943 ± 0.003 | 0.383 ± 0.002 | 0.570 ± 0.024 |
| S1 | P-k50 | 0.678 ± 0.012 | 0.579 ± 0.001 | 0.916 ± 0.001 | 0.938 ± 0.003 | 0.381 ± 0.001 | 0.575 ± 0.005 |
| S1 | P-k200 | 0.674 ± 0.004 | 0.582 ± 0.002 | 0.913 ± 0.004 | 0.939 ± 0.002 | 0.378 ± 0.001 | 0.573 ± 0.024 |
| S1 | P-type | 0.685 ± 0.009 | 0.593 ± 0.001 | 0.891 ± 0.001 | 0.936 ± 0.001 | 0.365 ± 0.003 | 0.519 ± 0.015 |
| S1 | P-leiden-2 | 0.661 ± 0.012 | 0.572 ± 0.002 | 0.882 ± 0.009 | 0.937 ± 0.002 | 0.380 ± 0.006 | 0.444 ± 0.021 |
| S1 | P-leiden-1 | 0.656 ± 0.006 | 0.575 ± 0.000 | 0.887 ± 0.004 | 0.934 ± 0.001 | 0.372 ± 0.001 | 0.474 ± 0.005 |
| S1 | P-leiden-0.5 | 0.649 ± 0.008 | 0.571 ± 0.003 | 0.884 ± 0.005 | 0.936 ± 0.002 | 0.363 ± 0.002 | 0.480 ± 0.028 |
| S1 | P-random | 0.624 ± 0.011 | 0.547 ± 0.005 | 0.874 ± 0.003 | 0.930 ± 0.007 | 0.354 ± 0.001 | 0.417 ± 0.030 |
| S2 | U | 0.625 ± 0.003 | 0.557 ± 0.002 | 0.879 ± 0.013 | 0.941 ± 0.003 | 0.388 ± 0.004 | 0.406 ± 0.030 |
| S2 | P-leiden-2 | 0.660 ± 0.003 | 0.576 ± 0.003 | 0.889 ± 0.001 | 0.936 ± 0.004 | 0.369 ± 0.002 | 0.498 ± 0.015 |
| S2 | P-leiden-1 | 0.656 ± 0.007 | 0.574 ± 0.002 | 0.885 ± 0.005 | 0.932 ± 0.001 | 0.362 ± 0.009 | 0.449 ± 0.017 |
| S2 | P-leiden-0.5 | 0.648 ± 0.017 | 0.571 ± 0.004 | 0.873 ± 0.002 | 0.929 ± 0.004 | 0.350 ± 0.005 | 0.450 ± 0.019 |
| S2 | P-random | 0.627 ± 0.010 | 0.550 ± 0.003 | 0.881 ± 0.009 | 0.931 ± 0.003 | 0.350 ± 0.003 | 0.462 ± 0.018 |

### Pairing diagnostics (mean over seeds; truth used for evaluation only)

| Setting | Arm | Coverage | Exact | Same type | Partner to true partner, U-latent distance | Random-cell reference |
|---|---|---|---|---|---|---|
| S1 | P-exact | 1.000 | 1.000 | 1.000 | 0.000 | 4.769 |
| S1 | P-k10 | 1.000 | 0.029 | 0.828 | 2.759 | 4.769 |
| S1 | P-k50 | 1.000 | 0.000 | 0.817 | 2.907 | 4.769 |
| S1 | P-k200 | 1.000 | 0.000 | 0.789 | 3.029 | 4.769 |
| S1 | P-type | 1.000 | 0.000 | 1.000 | 3.382 | 4.769 |
| S1 | P-leiden-2 | 0.917 | 0.001 | 0.667 | 3.136 | 4.786 |
| S1 | P-leiden-1 | 0.952 | 0.001 | 0.653 | 3.207 | 4.778 |
| S1 | P-leiden-0.5 | 0.962 | 0.001 | 0.584 | 3.404 | 4.771 |
| S1 | P-random | 1.000 | 0.000 | 0.109 | 4.770 | 4.769 |
| S2 | P-leiden-2 | 0.921 | 0.000 | 0.669 | 3.164 | 4.789 |
| S2 | P-leiden-1 | 0.948 | 0.000 | 0.654 | 3.254 | 4.785 |
| S2 | P-leiden-0.5 | 0.956 | 0.000 | 0.613 | 3.363 | 4.787 |
| S2 | P-random | 1.000 | 0.000 | 0.108 | 4.794 | 4.790 |

![S1](pairprecision_figures/S1_foscttm_map_by_resolution.png)
![S2](pairprecision_figures/S2_foscttm_map_by_resolution.png)

**P-type's MAP is circular.** P-type pairs cells by the same cell-type labels that MAP evaluates, so its MAP (0.790, level with P-exact) is not evidence of better integration. The same applies to its NMI and cell-type ASW. Judge P-type by FOSCTTM, which uses no labels.

## How the Leiden pseudo-pairs were built

1. **Embedding clustered:** the joint cell embedding of the finished (fine-tuned) **U model of the same setting and seed**. It consists of the 50-dimensional posterior means `u` from `encode_data` for RNA and ATAC, stacked without further scaling or batch correction. It is not the PCA/LSI input, the pretrain-stage embedding, or an embedding from any paired model.
2. **Cells included: training cells only.** S1 uses 26,107 RNA + 26,107 ATAC profiles; S2 uses 13,053 RNA (half A) + 13,054 ATAC (half B). **No validation or test cell was clustered or paired.** Verified on the saved files: every ID in the six U training embeddings and in all 18 Leiden `pairs.csv.gz` lists belongs to the training partition.
3. **Graph and clusters:** scanpy `neighbors(n_neighbors=15, random_state=seed)` on that embedding (Euclidean), then `leiden(flavor="igraph", n_iterations=2, directed=False, random_state=seed)` at resolution 0.5, 1 or 2.
4. **Pairs:** in each cluster, min(n_RNA, n_ATAC) RNA and ATAC cells are drawn at random without replacement and matched one-to-one; the rest stay unpaired. Neither labels nor true pairs are used. In S1 a cell can meet its true partner by chance (about 0.1% of pairs).
5. **Use:** a new paired model is trained from scratch on these pairs. U's weights are not reused, and clusters are not updated during training.

U itself was trained on training cells only; its internal 10% early-stopping split also comes from them. See Limits for the one indirect route by which held-out cells had influence.

## Verdicts on the pre-registered predictions

| Prediction | Verdict | Evidence |
|---|---|---|
| P-exact ≪ U on FOSCTTM | **Supported** | 0.0508 → 0.0271 (−47% of the means; −40%, −49%, −51% per seed) |
| The gain shrinks as k grows | **Inconclusive for k = 10–200** | Mean recovered fraction falls 0.91 → 0.89 → 0.87, but the steps are about as large as the seed SD and the order is monotonic only in seed 0. Even k = 200 keeps 87%. Precision does matter beyond that range: P-type recovers 0.49 and P-random is negative. |
| P-random gives no gain or hurts | **Supported (it hurts)** | FOSCTTM is worse and MAP lower than U in all 3 seeds of both settings |
| Decision rule: P-leiden-1 recovers ≥ 25% in S1 and improves on U in S2 | **Met** | S1: 0.46 / 0.53 / 0.63 (mean 0.54). S2: ΔFOSCTTM −0.0163 / −0.0158 / −0.0094 (mean 0.0528 → 0.0389, −26%) |

Resolution 1 was the pre-declared primary arm. Resolutions 0.5 and 2 are sensitivity analyses; both also exceed 25% in every S1 seed and improve on U in every S2 seed.

## Sensitivity check: stronger cross-prediction weight (λ = 0.1)

Six extra S1 fits (P-exact and P-leiden-1, seeds 0–2; array 10899892, commit `ffaca37`, 3.7 GPU-hours) with `lam_joint_cross = lam_real_cross = 0.1` instead of 0.02. `lam_cos` stays at 0.02, and everything else is unchanged. Each run used exactly the same pairs as its λ = 0.02 counterpart. U has no cross-prediction loss, so the same U runs are the baseline. This is an intentional deviation from the default λ and is not used for the decision rule.

| Arm | λ | FOSCTTM s0 / s1 / s2 | mean ± SD | MAP s0 / s1 / s2 | mean ± SD | Neighbor cons. | Recovered fraction s0 / s1 / s2 (vs P-exact at the same λ) |
|---|---|---|---|---|---|---|---|
| P-exact | 0.02 | 0.0286 / 0.0257 / 0.0269 | 0.0271 ± 0.0015 | 0.7896 / 0.7913 / 0.7914 | 0.7908 ± 0.0010 | 0.381 ± 0.003 | — |
| P-exact | 0.1 | 0.0246 / 0.0246 / 0.0253 | 0.0248 ± 0.0004 | 0.7918 / 0.7933 / 0.7944 | 0.7932 ± 0.0013 | 0.385 ± 0.002 | — |
| P-leiden-1 | 0.02 | 0.0388 / 0.0376 / 0.0370 | 0.0378 ± 0.0009 | 0.7808 / 0.7752 / 0.7801 | 0.7787 ± 0.0031 | 0.372 ± 0.001 | 0.46 / 0.53 / 0.63 (mean 0.54) |
| P-leiden-1 | 0.1 | 0.0389 / 0.0409 / 0.0376 | 0.0391 ± 0.0017 | 0.7815 / 0.7685 / 0.7800 | 0.7767 ± 0.0071 | 0.362 ± 0.001 | 0.38 / 0.38 / 0.58 (mean 0.44) |

- **True pairs gain a little:** P-exact FOSCTTM is lower at λ = 0.1 in all 3 seeds (mean −0.0023).
- **Leiden pseudo-pairs do not gain:** FOSCTTM is slightly higher in all 3 seeds (mean +0.0013, about 0 in seed 0), mean MAP does not improve, and neighbor conservation drops in every seed. A natural reading is that a stronger weight also enforces the wrong pairs more strongly; this was not tested directly.
- **The conclusion holds:** P-leiden-1 still recovers more than 25% in every seed, but the recovered fraction falls from 0.54 to 0.44. There is no reason here to raise λ for pseudo-pairs. λ was not tuned beyond these two values.

## Interpretation and limits

- **Cell-level precision is mostly unnecessary.** Neighbourhood-level partners (k ≤ 200, ≤ 3% exact) keep 87–91% of the gain.
- **Cell-type labels are not a substitute for neighbourhoods.** P-type has 100% same-type pairs but recovers about half. P-k200 has 79% same-type pairs and recovers 87%, so within-type position appears to matter.
- **The k arms are oracles.** Groups are formed on RNA, but partners come from the same cells' true ATAC profiles. They show what precision is needed, not what can be achieved without pairs.
- **Leiden pseudo-pairs do not improve everything.** Mean neighbor conservation is below U (S1 0.372 vs 0.387; S2 0.362 vs 0.388), and graph connectivity is slightly lower.
- **The paired loss alone does not explain the Leiden gain:** P-random uses the same loss and hurts. No arm compares against other self-training schemes, such as mutual nearest neighbours.
- **P-type's MAP, NMI and cell-type ASW are circular:** it pairs by the labels those metrics evaluate. FOSCTTM does not use labels.
- **Held-out cells influenced feature selection, in every arm.** No validation or test cells entered the Leiden clustering, pairing, PCA/LSI fits or training. However, the 2,000 highly variable genes were selected upstream on **all** cells, before any split (`data/collect/Ma-2020.ipynb`, `highly_variable_genes(n_top_genes=2000, flavor="seurat_v3")`). They also determine the canonical graph and its 45,464 peaks. This is unsupervised and identical for all arms, so it should not favour one arm, but absolute scores are not fully held-out.
- **Training length:** paired arms have a smaller data view, but upstream scales epochs accordingly. Mean fine-tune iterations are similar within a setting (S1: about 10,300–11,500; S2: about 9,100–10,600).
- **Same seed in both stages:** pretraining and fine-tuning stopped at the same epoch in 27 of the 45 main fits, against 0 of 14 in the earlier fits that used upstream `fit_SCGLUE`'s seed + 1. The logs confirm two separate phases, with fine-tuning starting from the pretrained weights. The likely cause is the canonical same-seed rule, which repeats the data order; `fit_SCGLUE` adds 1 to the seed to avoid that. It applies to every arm.
- **Scope:** one dataset, one data split, one S2 halving, 3 model seeds and validation cells only. No p-values. S2 halves come from one experiment, so there is no batch or donor shift; "realistic unpaired" holds only in that sense.

## Non-canonical sensitivity analysis (not used for any verdict)

14 fits made before the canonical audit (U in S1 and S2; P-exact, P-k10 and 2 seeds of P-k50 in S1) are in `results_summary_legacy_noncanonical.csv`. They show the same pattern: S1 FOSCTTM is about 0.056 for U, 0.025 for P-exact and 0.028 for P-k10 and P-k50.

## Compute and status

- GPU use: **34.2 h of H100 1g.10gb MIG slices** (22.7 canonical grid, 3.7 λ = 0.1 check, 6.8 non-canonical, 0.9 smoke), counted conservatively as full GPU-hours against the budget of 60.
- The optional λ = 0.1 check was approved by Pegah on 2026-12-15 and completed (6 fits, `configs/manifest_S1_lam.csv`).
- Non-canonical arrays 10684569 and 10684570: the remaining held tasks were cancelled on 2026-12-15 with Pegah's approval, after checking that all 45 canonical fits belong to arrays 10707870–10707873. No outputs were deleted.
- Commits are local only: no GitHub credentials in this session. Nothing was copied to `/project`.

