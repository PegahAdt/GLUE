# How precise do cell pairs need to be? A pair-precision sweep for GLUE, and label-free pseudo-pairs

**Branch:** `exp/pair-precision-sweep` (from `master` at `5a30146`, scglue 0.4.1; no changes inside `scglue/`)
**Results commits:** `43ae1b6` (45 canonical fits, report), `ffaca37` (report additions), `1cd257c` (λ = 0.1 check)
**Dataset:** SHARE-seq mouse skin (Ma et al., 2020); 3 model seeds per arm; 45 main fits + 6 sensitivity fits
**Author:** Pegah Aryadoost (MSc thesis, Simon Fraser University). Experiment carried out with a Claude Code agent on the Fir cluster, December 2026.

This document explains the experiment from start to finish. The agent's working report, with the full decisions log and every per-seed number, is `docs/thesis_exp/pairprecision_report.md`. Numbers below come from that report and from `thesis_exp/pairprecision/results_*.csv`.

---

## 1. Summary

- **Question.** Telling GLUE which RNA cell goes with which ATAC cell improves integration a lot. How accurate do those pairs have to be, and can useful pairs be built **without labels or true pairs**?
- **Design.** Train GLUE's paired model with pairs of controlled quality, from exact to random, and measure how much of the true-pair gain each recovers. Then test label-free pseudo-pairs built by clustering an unpaired GLUE model's embedding.
- **Answers.**
  1. **True pairs help a lot:** FOSCTTM 0.0508 → 0.0271 (−47%).
  2. **Neighbourhood-level pairs are almost as good.** Partners drawn from groups of ~10, 50 or 200 similar cells (almost never the exact partner) keep **87–91%** of the gain.
  3. **Same cell type alone is not enough:** P-type recovers about half (0.49).
  4. **Label-free Leiden pseudo-pairs recover 54%** of the gain on shared cells, and cut FOSCTTM by **26%** (0.0528 → 0.0389) when RNA and ATAC come from different cells.
  5. **Wrong pairs hurt.** Random pairs make every seed worse in both settings, and raising the pairing weight helps true pairs but slightly hurts pseudo-pairs.
- **Consequence.** This is the one intervention in the thesis so far that measurably improves unpaired integration without labels. The target for any pseudo-pairing method is **neighbourhood precision**, not exact matches.

---

## 2. Background and motivation

### 2.1 What "pairing" adds

SHARE-seq measures RNA and ATAC in the same cells, so the true pairs are known. Ordinary GLUE ignores them and aligns the modalities through the guidance graph and an adversarial discriminator. scglue's `PairedSCGLUEModel` can also use pairs: for each pair it adds cross-prediction losses (predict ATAC from the RNA cell's embedding and vice versa) and a cosine term that pulls the two embeddings together. Upstream defaults: `lam_joint_cross = lam_real_cross = lam_cos = 0.02`.

Earlier thesis Experiment M3 found that true pairs reduce FOSCTTM by about 46% relative to ordinary GLUE. But real unpaired data has no true pairs, so that result is only an upper bound.

### 2.2 The question behind the sweep

If pairs only need to be **roughly** right, a method that guesses partners from an unpaired model's embedding could capture much of the benefit. The sweep measures how fast the benefit falls as pairs get less precise. Its answer sets the target for a practical method.

### 2.3 Key quantities

- **FOSCTTM** (lower is better): for each validation cell, the fraction of cells in the other modality that sit closer to it than its true partner. 0.05 means the true partner beats 95% of the others.
- **MAP** (higher is better): how often a cell's nearest cross-modal neighbours share its cell type.
- **Recovered fraction** = (FOSCTTM_U − FOSCTTM_arm) / (FOSCTTM_U − FOSCTTM_P-exact), per seed. 1 means as good as true pairs; 0 means no better than unpaired; negative means worse.

  *Worked example (means):* the full gain is 0.0508 − 0.0271 = 0.0237. Leiden gains 0.0508 − 0.0378 = 0.0130. So it recovers 0.0130 / 0.0237 ≈ 0.55 (the per-seed mean is 0.54).

---

## 3. Experimental setup

### 3.1 Arms (how each picks an ATAC partner for each RNA cell)

| Arm | Partner | Uses truth? |
|---|---|---|
| U | none (ordinary GLUE) | no |
| P-exact | the true partner | yes |
| P-k10 / k50 / k200 | random member of the cell's k-means group of ~10 / 50 / 200 cells (groups on training-fit RNA PCA), taken from the true ATAC profiles | yes (oracle) |
| P-type | random cell of the same cell type | labels |
| P-leiden-0.5 / 1 / 2 | random cell from the same Leiden cluster of U's joint embedding, resolution 0.5 / 1 / 2 | **no** |
| P-random | random cell | no |

P-leiden-1 was the pre-declared primary label-free arm; 0.5 and 2 are sensitivity arms.

### 3.2 Settings

- **S1, shared cells:** all 26,107 training cells in both modalities, pairing hidden from U. All arms run.
- **S2, disjoint cells:** training IDs sorted, permuted with `default_rng(0)` and split: RNA from half A (13,053 cells), ATAC from half B (13,054 cells). No true partner exists in training, so only U, the Leiden arms and P-random run.

Grid: S1 10 arms × 3 seeds = 30 fits; S2 5 arms × 3 seeds = 15 fits; **45 fits**.

### 3.3 How the Leiden pseudo-pairs are built

1. Take the **finished U model of the same setting and seed** and encode the training cells of both modalities: 50-dimensional posterior means, stacked.
2. Build a 15-nearest-neighbour graph and run Leiden (`flavor="igraph"`, `n_iterations=2`, `random_state=seed`) at resolution 0.5, 1 or 2.
3. In each cluster, draw min(n_RNA, n_ATAC) cells of each modality at random and match them one-to-one. The rest stay unpaired.
4. Train a **new** paired model from scratch on these pairs.

**Only training cells** are clustered or paired; the agent verified this on all 18 saved pair lists. Neither labels nor true pairs are used.

### 3.4 Data, split, graph and configuration (canonical)

- **Data:** `rna_prepared.h5ad` / `atac_prepared.h5ad` (32,231 cells; 2,000 HVGs; 45,464 peaks) and the canonical guidance graph (47,464 vertices, 45,650 pairs, all weights 1).
- **Split:** thesis Experiment J (seed 8036221): 26,107 / 2,901 / 3,223.
- **Preprocessing** (`canonical_prep.py`): the `run_GLUE.py` recipe (normalize, HVG, log1p, scale, PCA 100; `scglue.data.lsi` 100 for ATAC), with every statistic fitted on training cells only.
- **Training:** the exact `run_GLUE.py` two-stage procedure (pretrain → balancing weights → fine-tune, same seed in both stages) with the canonical hyperparameters (`latent_dim=50`, `h_depth=2`, `h_dim=256`, `dropout=0.2`, `lam_graph=0.02`, `lam_align=0.05`, `lr=2e-3`, `neg_samples=10`, `val_split=0.1`, batch 128). Paired arms swap in `PairedSCGLUEModel`.
- **Partial pairing** works through cell names: paired cells share a name, unpaired cells keep modality-specific names, and `use_obs_names=True`. Every run asserts this at runtime.
- **Evaluation:** the 8 upstream integration metrics on the 2,901 validation cells. Test cells were never encoded or evaluated.
- `config_check.json`: `compliant: true` for all 45 fits.

---

## 4. Procedure

1. Discover data, split and graph from earlier thesis material; verify counts and hashes.
2. Implement the pairing arms, run driver and evaluation (`pairing.py`, `run.py`, `evaluate.py`) with tests.
3. Smoke test all 15 arm–setting combinations (3 epochs, 2,000 cells).
4. **Canonical audit.** The first runs used non-canonical preprocessing and `fit_SCGLUE`'s seed + 1 for fine-tuning. They were held, later cancelled, and kept only as a labelled sensitivity analysis.
5. Launch the canonical grid in three stages (`slurm/submit.sh`): U runs first, because the Leiden arms need U's embeddings, then S1 paired arms, then S2 paired arms.
6. Summarize, check compliance, verify every receipt.
7. **Sensitivity check:** λ = 0.1 for the cross-prediction losses (6 fits).

---

## 5. Results

### 5.1 S1, shared cells (validation, mean ± SD over 3 seeds)

| Arm | FOSCTTM | MAP | Recovered fraction (per seed) |
|---|---|---|---|
| U | 0.0508 ± 0.0034 | 0.758 | — |
| P-exact | 0.0271 ± 0.0015 | 0.791 | 1 by definition |
| P-k10 | 0.0293 ± 0.0005 | 0.788 | 0.94 / 0.87 / 0.92 (0.91) |
| P-k50 | 0.0299 ± 0.0001 | 0.790 | 0.93 / 0.84 / 0.89 (0.89) |
| P-k200 | 0.0301 ± 0.0010 | 0.788 | 0.87 / 0.86 / 0.89 (0.87) |
| P-type | 0.0392 ± 0.0017 | 0.790* | 0.51 / 0.39 / 0.57 (0.49) |
| P-leiden-2 | 0.0387 ± 0.0010 | 0.782 | 0.40 / 0.51 / 0.59 (0.50) |
| **P-leiden-1** | **0.0378 ± 0.0009** | 0.779 | **0.46 / 0.53 / 0.63 (0.54)** |
| P-leiden-0.5 | 0.0404 ± 0.0009 | 0.772 | 0.32 / 0.43 / 0.52 (0.43) |
| P-random | 0.0634 ± 0.0012 | 0.737 | −0.77 / −0.51 / −0.38 (−0.55) |

\* **P-type's MAP is circular.** It pairs by the same labels MAP scores, so its MAP (and NMI and cell-type ASW) is not evidence of better integration. Judge it by FOSCTTM.

### 5.2 S2, disjoint cells

| Arm | FOSCTTM | Change vs U, per seed | MAP |
|---|---|---|---|
| U | 0.0528 ± 0.0020 | — | 0.758 |
| P-leiden-2 | 0.0377 ± 0.0019 | −0.018 / −0.016 / −0.011 | 0.778 |
| **P-leiden-1** | **0.0389 ± 0.0023** | −0.016 / −0.016 / −0.009 | 0.775 |
| P-leiden-0.5 | 0.0421 ± 0.0008 | −0.012 / −0.010 / −0.010 | 0.769 |
| P-random | 0.0641 ± 0.0057 | +0.014 / +0.013 / +0.007 | 0.731 |

Every Leiden resolution beats U in every seed.

![S1](pairprecision_figures/S1_foscttm_map_by_resolution.png)
![S2](pairprecision_figures/S2_foscttm_map_by_resolution.png)

### 5.3 Pair quality (truth used for diagnosis only)

| Arm (S1) | Exact partner | Same cell type | Distance to true partner in U's latent space (random ≈ 4.77) |
|---|---|---|---|
| P-k10 | 2.9% | 82.8% | 2.76 |
| P-k50 | 0% | 81.7% | 2.91 |
| P-k200 | 0% | 78.9% | 3.03 |
| P-type | 0% | 100% | 3.38 |
| P-leiden-1 | 0.1% | 65.3% | 3.21 |
| P-random | 0% | 10.9% | 4.77 |

P-k200 has fewer same-type pairs than P-type but recovers much more of the gain (0.87 vs 0.49). What matters is being **near** the true partner, not sharing its label.

### 5.4 Side effects

Leiden pairing slightly lowers neighbour conservation (S1 0.372 vs U 0.387; S2 0.362 vs 0.388) and graph connectivity, so each modality's own structure is kept a little less well.

### 5.5 Sensitivity: stronger cross-prediction weight (λ = 0.1)

| Arm | FOSCTTM at λ = 0.02 | at λ = 0.1 | Recovered fraction at λ = 0.1 |
|---|---|---|---|
| P-exact | 0.0271 | 0.0248 (better in all 3 seeds) | — |
| P-leiden-1 | 0.0378 | 0.0391 (worse in all 3 seeds) | 0.38 / 0.38 / 0.58 (0.44) |

A stronger weight helps when every pair is right and hurts a little when some are wrong. There is no reason to raise λ for pseudo-pairs; a lower λ, or a per-pair confidence weight, is the natural next test.

### 5.6 Verdicts on the pre-registered predictions

| Prediction | Verdict | Evidence |
|---|---|---|
| P-exact ≪ U | **Supported** | −47% (per seed −40%, −49%, −51%) |
| Gain shrinks as k grows | **Inconclusive for k = 10–200** | 0.91 → 0.89 → 0.87, steps about the size of the seed SD |
| P-random gives no gain or hurts | **Supported (hurts)** | Worse in every seed of both settings |
| Decision rule: P-leiden-1 recovers ≥ 25% in S1 and beats U in S2 | **Met** | S1 0.46 / 0.53 / 0.63; S2 −26% mean |

---

## 6. What this means for the thesis

1. **A usable, label-free improvement.** Pseudo-pairs from an unpaired GLUE model's own embedding lower FOSCTTM by about a quarter, with no labels and no true pairs. Nothing in the encoder-architecture line (GAT, GATED) achieved a comparable, consistent gain.
2. **The target is neighbourhood precision.** Groups of 200 cells keep 87% of the gain. Improving pseudo-pairs means placing partners closer to the true neighbourhood, measured by the distance diagnostic in Section 5.3.
3. **Precision beats coverage.** Wrong pairs hurt, and weighting them more hurts more. Confidence filtering (pair only confident cells) and per-pair weights are the obvious next variants, together with mutual nearest neighbours and iterative re-pairing.
4. **Novelty.** Pairing by mutual nearest neighbours or optimal transport already exists (Seurat anchors, SCOT, uniPort, scCotag). The new contribution is the **precision sweep** (how accurate pairs need to be) and the diagnostic, not the idea of pseudo-pairing itself.

---

## 7. Limitations

- **One dataset, one split, one S2 halving, 3 seeds**, validation cells only; no p-values.
- **No batch or donor shift.** S2's halves come from the same experiment. A genuinely unpaired test (separate experiments or donors) is still needed.
- **The k arms are oracles.** They show what precision is needed, not what is achievable without truth.
- **Feature selection used all cells.** The 2,000 HVGs, and so the graph, were chosen before the split. This is unsupervised and identical for every arm, so comparisons are unaffected, but absolute scores are not strictly held out.
- **Same seed in both training stages.** This follows `run_GLUE.py`, the GLUE benchmark script; scglue's `fit_SCGLUE` instead adds 1 to the seed to avoid repeating the data order. Pretraining and fine-tuning stopped at the same epoch in 27 of 45 fits. It applies to every arm.
- **No comparison with other pseudo-pairing schemes** (MNN, optimal transport).
- **Untuned baseline.** U uses the canonical hyperparameters; a tuned U is the first control to add.

---

## 8. Reproducibility

### 8.1 Where everything is

| What | Where |
|---|---|
| Code, configs, tables, compliance | `thesis_exp/pairprecision/` |
| Tests | `tests/thesis_exp/pairprecision/` |
| Figures | `docs/thesis_exp/pairprecision_figures/` |
| Working report and decisions log | `docs/thesis_exp/pairprecision_report.md` |
| Run outputs | `/scratch/paa40/glue_thesis_exp/pairprecision/outputs/` (not in git; back up to `/nearline/6001426/paa40/GLUE-20261214/experiments/`) |

### 8.2 Environment (Fir)

- Modules: `StdEnv/2023 python/3.11 scipy-stack/2024b bedtools/2.31.0 igraph/0.10.13`.
- Wheelhouse venv built per job in `$SLURM_TMPDIR` (`build_venv.sh`): torch 2.5.1 (pinned < 2.6, because upstream calls `torch.load` without `weights_only=False`), anndata 0.11.4, scanpy 1.11.5, numpy 2.1.1; scglue installed editable from this clone.
- `NUMBA_THREADING_LAYER=workqueue` (`env.sh`).
- GPU: `--account=def-chauvec --gres=gpu:nvidia_h100_80gb_hbm3_1g.10gb:1 --cpus-per-task=4 --mem=24G`.

### 8.3 Commands, in order

Run from the repository root (the scripts are run as modules):

```bash
pytest tests/thesis_exp/pairprecision                        # CPU tests, including partial pairing
sbatch thesis_exp/pairprecision/slurm/prep.sbatch            # canonical_prep: training-fit PCA/LSI
python -m thesis_exp.pairprecision.make_grid                 # configs/ and manifests
bash thesis_exp/pairprecision/slurm/submit.sh                # staged: U → S1 paired → S2 paired
python -m thesis_exp.pairprecision.summarize                 # results_summary.csv, results_aggregate.csv
python -m thesis_exp.pairprecision.config_check S1_U_s0      # config_check.json
```

The λ = 0.1 check uses `configs/manifest_S1_lam.csv` with the same array script.

### 8.4 Checking a reproduction

- `config_check.json` should report `compliant: true`.
- Every paired run's `receipt.json` should show `partial_pairing_check.pass = true`.
- S1 U FOSCTTM should be near 0.05 and P-exact near 0.027; P-random should be worse than U in every seed.

### 8.5 Compute

34.2 MIG slice-hours (22.7 canonical grid, 3.7 λ check, 6.8 non-canonical, 0.9 smoke) of a 60-hour budget, counting each slice-hour as a full GPU-hour.
