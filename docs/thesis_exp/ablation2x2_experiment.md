# Message passing vs graph likelihood: how does GLUE's guidance graph shape integration?

**Branch:** `exp/graph-ablation-2x2` (from `master` at `5a30146`, scglue 0.4.1)
**Results commit:** `0e42175` (code, configs, results tables, figures and the agent's working report `docs/thesis_exp/ablation2x2_report.md`)
**Datasets:** SHARE-seq mouse skin (Ma et al., 2020) and 10x Multiome PBMC; 3 model seeds per condition; 48 fits
**Author:** Pegah Aryadoost (MSc thesis, Simon Fraser University). Experiment carried out with a Claude Code agent on the Fir cluster, December 2026.

This document explains the experiment from start to finish: why it was run, what was done, what was found and how to reproduce it. The shorter working report, with every per-seed table and the full decisions log, is `docs/thesis_exp/ablation2x2_report.md`. All numbers below come from that report and from `thesis_exp/ablation2x2/results_*.csv`.

---

## 1. Summary

- **Question.** GLUE's guidance graph reaches the model through two routes: **message passing** in the graph encoder and the **graph likelihood** in the loss. Which route does the work of aligning RNA and ATAC?
- **Design.** A 2×2 ablation switches each route on or off (C1–C4), plus two conditions on a degree-preserving rewired graph (C5, C6). All use the canonical thesis configuration.
- **Answer.**
  1. **Either route alone is enough on SHARE-seq.** Message passing alone (C3) matches full GLUE (C1) on FOSCTTM in all three data settings. The likelihood alone (C2) is close on SHARE-seq S1, slightly worse in S2, and failed completely in one of three PBMC seeds.
  2. **Removing both routes breaks alignment** (C4: FOSCTTM 0.30–0.56 in all 9 runs).
  3. **The graph's content matters.** On a rewired graph, alignment fails even with both routes on (C5, C6).
  4. **Failures are silent.** The failed PBMC C2 run matched the wrong cell types while its discriminator loss looked normal.
- **Consequence for the thesis.** The redundancy experiment (`exp/redundancy-certificate`) showed that message passing does not change *what* GLUE can represent. This experiment shows that it still changes *where training ends up*, strongly enough to align the modalities on its own. The earlier statement "the graph constrains the model mainly through the graph likelihood" must be replaced (Section 6).

---

## 2. Background and motivation

### 2.1 Two routes from the graph into the model

GLUE (Cao & Gao, *Nature Biotechnology* 2022) links genes and ATAC peaks in a guidance graph. Every vertex has a free embedding row in a table `R`, initialized to zero.

1. **Message passing.** The graph encoder computes `H = A·R`, where `A` holds the normalized edge weights and signs, including self-loops. Each gene's embedding is therefore mixed with its linked peaks' rows, and vice versa.
2. **Graph likelihood.** A loss term rewards a large dot product between the embeddings of linked gene–peak pairs, and a small one for randomly sampled non-pairs (weighted by `lam_graph = 0.02`).

The feature embeddings then serve as decoder weights: a cell's predicted expression of a gene depends on the dot product of the cell's embedding with that gene's embedding.

### 2.2 Why ask

The redundancy experiment proved that, whenever `A` is invertible, any trained model with message passing can be rewritten exactly as a model without it (`R' = A·R`). That suggested message passing is just a reparameterization, so the graph's only real effect would come through the likelihood. If that were true:
- turning message passing off (C2) should change nothing
- turning the likelihood off (C3) should hurt

Those were the pre-registered predictions. The experiment tests them directly.

### 2.3 Why a rewired-graph control

If C1 aligns and C4 does not, the graph matters. But that could be because *any* sparse gene–peak coupling helps, not because the *right* pairs are linked. Rewiring keeps every vertex's degree and every edge's weight and sign, but scrambles which gene links to which peak (only 0.14% of SHARE-seq pairs survive). If the content matters, C5 and C6 should fail.

---

## 3. Experimental setup

### 3.1 Conditions

| ID | Message passing | Graph likelihood | Graph |
|---|---|---|---|
| C1 | on | on | original (upstream GLUE) |
| C2 | **off** | on | original |
| C3 | on | **off** | original |
| C4 | **off** | **off** | original |
| C5 | on | on | degree-preserving rewired |
| C6 | **off** | on | degree-preserving rewired |

- **Message passing off:** the encoder uses its free vertex table directly (`H = R`), with no graph convolution.
- **Likelihood off:** only the graph reconstruction term gets weight 0. The KL term on the feature embeddings is kept.

### 3.2 Data settings

- **SHARE-seq S1:** all 26,107 training cells in both modalities, with the pairing hidden from the model.
- **SHARE-seq S2:** RNA from one half of the training cells, ATAC from the other half, so the modalities share no cells.
- **PBMC S1:** all 7,801 PBMC training cells, pairing hidden.

Grid: SHARE-seq C1–C6 × S1/S2 × 3 seeds (36 fits) and PBMC C1–C4 × S1 × 3 seeds (12 fits) = **48 fits**.

### 3.3 Data, split and graph (canonical)

| Item | SHARE-seq | PBMC |
|---|---|---|
| Cells | 32,231 per modality | 9,631 per modality |
| Split (train / val / test) | 26,107 / 2,901 / 3,223 (thesis Experiment J split, seed 8036221) | 7,801 / 866 / 964 (sorted IDs, `default_rng(0)`, 81/9/10%) |
| Genes / peaks modelled | 2,000 HVGs / 45,464 | 2,000 HVGs / 13,205 |
| Graph | 47,464 vertices, 45,650 gene–peak pairs, all weights 1 | 15,205 vertices, 13,493 pairs, all weights 1 |
| Graph recipe | `gene_region=combined`, `promoter_len=2000`, `extend_range=0` | same |

PBMC RNA counts come from `layers["counts"]` of the canonical glue-ready file, because its `X` holds scaled values. A check in `prepare.py` caught this.

### 3.4 Model configuration

The exact two-stage procedure of the GLUE benchmark script `evaluation/workflow/scripts/run_GLUE.py`: pretrain with `align_burnin=inf` → balancing weights (`resolution=1.0`, `cutoff=0.5`, `power=4.0`) → fine-tune, **same seed in both stages**. Hyperparameters: `latent_dim=50`, `h_depth=2`, `h_dim=256`, `dropout=0.2`, `lam_graph=0.02`, `lam_align=0.05`, `lr=2e-3`, `neg_samples=10`, `val_split=0.1`, batch 128. PCA (RNA) and LSI (ATAC), 100 components each, fitted on training cells only. `config_check.json` confirms all 48 runs are compliant.

### 3.5 Code changes

Two flags, both defaulting to upstream behaviour (tested bitwise against untouched `master`):
- `SCGLUEModel(message_passing=True)` in the graph encoder
- `compile(graph_nll_weight=1.0)` in the trainer

### 3.6 Evaluation

Validation cells only (SHARE-seq 2,901, PBMC 866); **test cells were never evaluated**. Primary metric: FOSCTTM (0 perfect, 0.5 chance). Also cell-type MAP, neighbour conservation, NMI, ASW, graph connectivity, Seurat alignment, a fixed graph probe (2,000 original pairs + 20,000 non-pairs) and, added afterwards, cell-type centroid matching.

---

## 4. Procedure

1. **Discover inputs** from earlier thesis material; verify graph structure and split membership by SHA-256 (`prepare_receipt_*.json`).
2. **Implement the two flags** with tests (`tests/thesis_exp/ablation2x2/`).
3. **Prepare** each dataset: split, preprocessing fitted on training cells, S2 halves, rewired graphs (`prepare.py`).
4. **Smoke test** all 16 configurations at 3 epochs per stage on 2,000 cells, in one GPU job.
5. **Canonical audit.** The first runs used `scglue.models.fit_SCGLUE`, which adds 1 to the seed before fine-tuning; the canonical `run_GLUE.py` does not. `train.py` was switched to the explicit procedure, and the 8 finished non-canonical fits were set aside.
6. **Full grid:** 48 fits in one Slurm array (`%8` concurrency, ≈23 min per SHARE-seq fit on a 1g.10gb H100 MIG slice), all from commit `baead07` with a clean tree.
7. **Summarize** (`summarize.py`), **check compliance** (`check_config.py`), **plot** (`figures.py`).
8. **Post hoc diagnostic:** centroid matching, to tell noisy failures from wrong-cell-type failures.

---

## 5. Results

### 5.1 FOSCTTM (validation, mean ± SD over 3 seeds; lower is better)

| Condition | SHARE-seq S1 | SHARE-seq S2 | PBMC S1 |
|---|---|---|---|
| C1 both on | 0.054 ± 0.002 | 0.054 ± 0.004 | 0.036 ± 0.004 |
| C2 message passing off | 0.056 ± 0.003 | 0.067 ± 0.013 | 0.272 ± 0.391 |
| C3 likelihood off | 0.056 ± 0.002 | 0.050 ± 0.002 | 0.037 ± 0.003 |
| C4 both off | 0.407 ± 0.115 | 0.416 ± 0.101 | 0.538 ± 0.022 |
| C5 rewired, both on | 0.475 ± 0.120 | 0.370 ± 0.011 | not run |
| C6 rewired, MP off | 0.352 ± 0.127 | 0.370 ± 0.108 | not run |

Per seed:
- **C3 minus C1** ranges from −0.007 to +0.005 across all 9 matched pairs.
- **C2 minus C1** is +0.0002, −0.0002, +0.0069 in SHARE-seq S1; positive in all 3 S2 seeds (+0.007, +0.023, +0.009); and +0.683, +0.006, +0.018 on PBMC (seed 0 failed, FOSCTTM 0.724).

![FOSCTTM](figures/ablation2x2_foscttm.png)

### 5.2 Secondary metrics

| Condition | MAP S1 / S2 / PBMC | Neighbour conservation S1 / S2 / PBMC |
|---|---|---|
| C1 | 0.755 / 0.758 / 0.891 | 0.383 / 0.389 / 0.370 |
| C2 | 0.748 / 0.744 / 0.867 | 0.348 / 0.348 / 0.353 |
| C3 | 0.755 / 0.758 / 0.888 | 0.372 / 0.378 / 0.364 |
| C4 | 0.665 / 0.665 / 0.808 | 0.327 / 0.322 / 0.337 |

C2 is below C1 on both MAP and neighbour conservation in **all 9** matched pairs. So removing message passing has a small but consistent cost that SHARE-seq FOSCTTM barely shows.

### 5.3 Graph probe

| Condition | AUROC, original pairs vs non-pairs (S1 / S2 / PBMC) |
|---|---|
| C1 | 0.999 / 1.000 / 0.978 |
| C2 | 0.998 / 0.998 / 0.957 |
| C3 | 0.763 / 0.757 / 0.651 |
| C4 | 0.401 / 0.363 / 0.370 |
| C5, C6 | 0.50–0.53 |

With the likelihood off, embeddings are never trained to reconstruct edges, yet C3 still ranks real pairs above chance. Message passing alone leaves linked genes and peaks partly similar; C4 does not.

### 5.4 Are failed runs noisy, or wrong?

For each cell type with ≥ 10 validation cells: is its nearest ATAC centroid the same type?

| Condition | Cell types matched, seeds 0 / 1 / 2 |
|---|---|
| C1, C3 (all settings) | all or all but one |
| C4 SHARE-seq S1 | 4/21, 6/21, 3/21 |
| C5 SHARE-seq S1 | 0/21, 1/21, 2/21 |
| PBMC C2 | **1/16**, 16/16, 15/16 |
| PBMC C4 | 1/16, 1/16, 1/16 |

The degraded runs mostly overlay the **wrong** cell types; in PBMC C2 seed 0, for example, CD14 monocytes land on CD8 naive T cells. Their discriminator losses stay near ln 2 ≈ 0.693, like the good runs, so **the training losses cannot detect these failures**.

### 5.5 Convergence

Runs with the same seed stop at nearly the same epoch in every condition, because they share the internal validation split and data order. In SHARE-seq S1 seed 0, epoch-to-epoch changes in validation RNA loss correlate at 0.98 between C1 and C2. C2 ends with a higher graph loss than C1 in all 9 pairs.

### 5.6 Verdicts on the pre-registered predictions

| Prediction | Verdict | Evidence |
|---|---|---|
| C2 ≈ C1 | **Not supported as stated** | Holds for SHARE-seq S1 FOSCTTM only. S2 worse in all 3 seeds; one complete PBMC failure; MAP and neighbour conservation lower in all 9 pairs |
| C3 clearly worse than C1 | **Not supported** | FOSCTTM differences −0.007 to +0.005 in all 9 pairs |
| C4 clearly worse than C1 | **Supported** | Worse in all 9 pairs, by 0.24–0.52 |
| C5, C6 worst or close to C3 | **Partly supported** | Far worse than C1 (+0.15 to +0.51); overlap with C4; not close to C3 |
| S2 harder than S1 | **Not supported** | C1 is 0.054 in both |

**Is C3 ≈ C1 an artefact of S1's shared cells?** No. C3 also matches C1 in S2, where the modalities share no cells, and C4 fails in S1 despite the same advantage.

---

## 6. What this means for the thesis

### 6.1 Why message passing works even though it is "only a reparameterization"

The reparameterization result says both models can reach **the same set of solutions with the same losses**. That forces the same outcome only when one solution is uniquely best. Without a graph, GLUE's loss has many equally good solutions: an aligned one and many where the ATAC side is rotated or flipped relative to the RNA side (the C4 runs and the failed PBMC run are such solutions, with normal-looking losses). Which one training reaches depends on its path.

Message passing changes the path. A small example: a gene `g` and peak `p` mixed as `h_g = 0.75·r_g + 0.25·r_p`, `h_p = 0.25·r_g + 0.75·r_p` (invertible). Starting from `r = (0, −0.1)`, with the RNA data pulling `h_g` towards 2 and the ATAC data happy with `h_p = +2` or `−2`:
- **Without mixing**, `h_p` keeps its initial sign and ends at **−2** (misaligned).
- **With mixing**, a quarter of the strong RNA pull on the gene leaks into the peak early on, flips `h_p` to the gene's side, and it ends at **+2** (aligned).

Both endpoints have loss 0, and both are reachable in both models. Only the path differs.

### 6.2 Corrected statement

> *"Message passing in GLUE's graph encoder does not change the set of representable solutions (whenever the propagation matrix is invertible), but it changes which solution training reaches. Starting from a zero-initialized vertex table, it couples each gene's updates to its linked peaks, and on SHARE-seq and PBMC this implicit bias alone is enough to align the modalities. The graph likelihood is a second, partly redundant route; with both routes removed, or with a rewired graph, alignment fails."*

This replaces the last sentence of the corrected statement in `exp/redundancy-certificate` ("the guidance graph therefore constrains the model mainly through the graph likelihood").

### 6.3 Practical consequences

- **Encoder changes (GATED-GLUE, GAT-GLUE) can affect results through training**, even though learned gate values cannot be interpreted.
- **There is little room above C1.** C1 and C3 both sit at ≈ 0.054 on SHARE-seq, so making the graph pathway better is unlikely to improve integration much. Label-free pseudo-pairing (`exp/pair-precision-sweep`) reached 0.039.
- **Check failed runs with labels or centroids, not losses.** Any method that builds on an unpaired GLUE model (for example pseudo-pairs) should first check that model's alignment.

---

## 7. Limitations and deviations

- **Missing condition:** message passing on a rewired graph with the likelihood off. Without it, it is untested whether C3 needs the *correct* graph. About 6 fits (2 GPU-hours) on SHARE-seq.
- **PBMC C2:** one failure in 3 seeds shows it can happen, not how often.
- **One rewiring** (graph seed 0) for C5/C6.
- **S2 changes two things:** cells are disjoint *and* each modality has half as many.
- **Defaults only:** other `lam_graph` or `lam_align` values could shift the balance.
- **The graph probe is not held out:** its positive pairs were in training for C1–C4.
- **Logging bug:** `receipt.json` records pretrain's restored epoch under fine-tuning. Result tables read checkpoints directly and are unaffected; `train.py` is fixed with a regression test.
- **Deviations from the thesis pipeline:** preprocessing statistics fitted on training cells only; repository on `/scratch` (file quota on `/project`).
- **Feature selection used all cells.** The 2,000 HVGs, and so the graph, were chosen upstream before any split. This is unsupervised and identical for every condition, so comparisons are unaffected, but absolute scores are not strictly held out.

---

## 8. Reproducibility

### 8.1 Where everything is

| What | Where |
|---|---|
| Code, configs, tables, compliance proof | this branch, `thesis_exp/ablation2x2/` |
| Tests | `tests/thesis_exp/ablation2x2/` |
| Figures | `docs/thesis_exp/figures/ablation2x2_*.png` |
| Working report and decisions log | `docs/thesis_exp/ablation2x2_report.md` |
| Run outputs (models, embeddings, logs) | `/scratch/paa40/glue_thesis_exp/ablation2x2/outputs/` (not in git; back up to `/nearline/6001426/paa40/GLUE-20261214/experiments/`) |

### 8.2 Environment (Fir)

- Modules: `StdEnv/2023` wheelhouse, `gcc/12.3 igraph/0.10.13` (for `leidenalg==0.10.2`).
- A fresh venv per job in `$SLURM_TMPDIR` from `requirements.txt` (`slurm/job_env.sh`).
- `NUMBA_THREADING_LAYER=workqueue` (avoids a segfault in SVD).
- GPU: `--gpus=nvidia_h100_80gb_hbm3_1g.10gb:1`, 4 CPUs, 24 GB, account `def-chauvec`.

### 8.3 Paths to adjust

`prepare.py` reads the SHARE-seq inputs from `GlUE_Exp/GLUE/evaluation/shareseq_ma2020/data/{rna,atac}_prepared.h5ad` and `guidance.graphml.gz`, the Experiment J split, and the PBMC canonical glue-ready files and guidance graph. Exact paths and SHA-256 values are in `prepare_receipt_shareseq.json` and `prepare_receipt_pbmc.json`. Output paths in the `slurm/*.sbatch` headers point to `/scratch/paa40/glue_thesis_exp/ablation2x2/`.

### 8.4 Commands, in order

```bash
cd thesis_exp/ablation2x2
pytest ../../tests/thesis_exp/ablation2x2                    # flag and helper tests (CPU)
sbatch slurm/prepare.sbatch shareseq                          # splits, preprocessing, rewired graph
sbatch slurm/prepare.sbatch pbmc
python make_configs.py                                        # writes configs/ and manifests
sbatch --array=1-48%8 slurm/train_array.sbatch manifest_full.txt
python summarize.py --runs-dir /scratch/paa40/glue_thesis_exp/ablation2x2/outputs/runs_canonical --tag runs
python check_config.py <run dirs>                             # writes config_check.json
python figures.py
```

### 8.5 Checking a reproduction

- `config_check.json` should report `"compliant": true` with no problems.
- SHARE-seq S1 C1 FOSCTTM should be close to 0.054; exact values vary with GPU and library versions.
- C4 should fail (FOSCTTM > 0.25) in every seed.

### 8.6 Compute

17.2 GPU-hours of a 60-hour budget, counting each 1g.10gb MIG slice-hour as a full GPU-hour: 13.8 for the grid, 3.0 for the set-aside non-canonical array, 0.35 for smoke checks.
