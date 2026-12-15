# Held-out edge scoring: does GLUE's regulatory score measure the data, or just echo the graph?

**Branch:** `exp/heldout-edge-scoring` (from `master` at `5a30146`, scglue 0.4.1; no changes inside `scglue/`)
**Results commit:** `5ba8c5e` (code, configs, result tables, figures, compliance proof and the agent's working report `docs/thesis_exp/heldout_report.md`)
**Dataset:** 10x Multiome PBMC (human), canonical thesis graph; 36 fits (18 main + 18 decoy), 3 model seeds
**Author:** Pegah Aryadoost (MSc thesis, Simon Fraser University). Experiment carried out with a Claude Code agent on the Fir cluster, December 2026.

This document explains the experiment from start to finish. The agent's working report, with the decisions log and every table, is `docs/thesis_exp/heldout_report.md`. Numbers below come from that report and from `thesis_exp/heldout/results/`. A companion experiment repeats the analysis on the GLUE paper's own graph: branch `exp/heldout-paper-graph`.

---

## 1. Summary

- **Question.** GLUE scores each gene–peak pair by the cosine similarity of their feature embeddings and treats a high score as regulatory evidence. But training pulls every graph edge's two embeddings together. Does a high score reflect the data, or only the fact that the pair was in the graph?
- **Method.** **Cross-fitted (held-out) scoring.** Split the graph's gene–peak relationships into 5 folds; score each fold with a model trained **without** it. Compare that score, and the standard in-sample score, against independent evidence: GTEx whole-blood eQTL and promoter-capture Hi-C (pcHi-C), within distance ranges.
- **Answers.**
  1. **The standard in-sample score is saturated.** Linked pairs average cosine ≈ 0.75 in the full model, against ≈ 0.30 when held out; the score mostly says "this pair is an edge".
  2. **Against eQTL, the in-sample score is at or below chance** (AUROC 0.483 overall, 0.401 within gene). **Held-out scoring recovers real signal** (0.580 overall, 0.634 within gene): +0.097 and +0.233, consistent across all 3 seeds.
  3. **Held-out scoring beats distance only in the 2–50 kb range** and does not beat a simple correlation computed from paired cells.
  4. **pcHi-C is weak for every score** (AUROC 0.46–0.62), so it cannot decide the comparison.
  5. **The decoy test did not separate the two scores** within distance bins. An apparent in-sample advantage on one subset was explained by peak degree.
- **Consequence.** On the thesis graph, GLUE's standard regulatory score is not informative; it reflects graph membership. Removing each edge's own pull is the more honest way to read GLUE's embeddings.

---

## 2. Background and motivation

### 2.1 How GLUE scores regulation

After training, GLUE gives every gene and peak a 50-number feature embedding. The paper scores a gene–peak pair by the **cosine similarity** of their embeddings (−1 to 1) and calls high-scoring pairs candidate regulatory links, optionally filtered by a permutation test (`scglue.genomics.regulatory_inference`).

### 2.2 The concern

Every graph edge contributes a graph-likelihood term that rewards a large dot product between its two embeddings. And, as `exp/graph-ablation-2x2` showed, message passing also drags linked embeddings together during training. So a linked pair can score high **because it was linked**, independently of whether the RNA and ATAC data show co-activity.

### 2.3 The fix being tested

A pair's **held-out** score comes from a model whose graph did not contain that pair. Nothing pulled the two embeddings together, so any similarity must come from the data. If the in-sample score mostly reflects graph membership, the held-out score should agree better with independent evidence of regulation.

### 2.4 Key terms

- **eQTL positive:** a GTEx v8 whole-blood significant variant for the gene lies inside the peak.
- **pcHi-C positive:** the peak lies within 1 kb of a fragment that physically contacts the gene's promoter (CHiCAGO score > 5 in blood cell types).
- **AUROC:** pick one positive and one negative pair at random; AUROC is the chance the positive scores higher. 0.5 is a coin flip.
- **Within distance bins:** nearby peaks are much more often positive, so a score that simply prefers close peaks looks good overall. Comparing within bins (0–2, 2–10, 10–50, 50–150, ≥ 150 kb) removes that advantage.
- **Within gene:** AUROC computed among one gene's peaks, then averaged over genes.

---

## 3. Experimental setup

### 3.1 Data, split and graph (canonical)

- **Cells:** 10x Multiome PBMC, 9,631 per modality. Split 7,801 / 866 / 964 (sorted IDs, `default_rng(0)`, 81/9/10%). Training is **unpaired**: modality-specific cell names, shuffled ATAC rows, no labels. Validation cells are used for integration metrics; **test cells were never loaded**.
- **Counts:** raw RNA counts (verified equal to the canonical glue-ready `layers["counts"]`; integers, per-cell totals 1,006–22,586).
- **Graph:** `gene_region=combined`, `extend_range=0`: each gene links to peaks overlapping its gene body or 2 kb promoter. Restricted to 2,000 HVGs: 15,205 vertices, 13,493 gene–peak pairs, all weights 1.
  - Median 4 relationships per gene (max 85); 209 HVGs have none.
  - 96% of peaks link to exactly one gene.
  - Median TSS distance 66 kb, and 28% of pairs are ≥ 150 kb away. Because the graph links only gene bodies, these distant pairs are **intronic peaks in long genes**, not extragenic enhancers.

### 3.2 Model

The canonical two-stage `run_GLUE.py` procedure (pretrain → balancing weights → fine-tune, same seed), with the canonical hyperparameters (`latent_dim=50`, `h_depth=2`, `h_dim=256`, `dropout=0.2`, `lam_graph=0.02`, `lam_align=0.05`, `lr=2e-3`, `neg_samples=10`, `val_split=0.1`, batch 128; PCA/LSI 100 fitted on training cells). `config_check.json`: `compliant: true` for all 36 runs.

### 3.3 Folds and scores

- **Folds:** 5 folds of gene–peak relationships, stratified by gene and distance (each gene's relationships sorted by distance and dealt round-robin). The fold-*f* model trains on the graph without fold *f* (both directions removed; all vertices and self-loops kept). About 2,600 peaks become isolated in each fold model.
- **Fits:** 5 folds × 3 seeds + 3 full-graph models = 18.
- **Scores for each relationship:**
  - `S_insample`: cosine from the full-graph model (the standard GLUE score).
  - `S_heldout`: cosine from the fold model that excluded it, computed with **that model's own graph** (using the full graph would leak the held-out edge through `A·R`), averaged over seeds.
  - `distance`: −|TSS distance|.
  - `metacell_corr`: a **paired** baseline. 260 metacells from the RNA latent, CPM-normalized counts, Spearman correlation. Usable only because PBMC cells are paired.
  - `random`.

### 3.4 Ground truth

Ported line by line from the GLUE paper's `experiments/RegInf/s01_preprocessing.py`. pcHi-C fragments lifted from hg19 to hg38; pairs under 10 kb excluded for pcHi-C (fragment resolution). The universe is graph relationships only, since held-out scores exist only for edges. 95% CIs from 1,000 bootstrap resamples over genes.

### 3.5 Decoy test (step 4)

25% of relationships (3,373) were replaced by **decoys**: a peak at a similar distance (±25%) on the same chromosome that is not linked to the gene, with weight 1 and sign +1 like every real edge. A 5-fold + full scheme was retrained (3 seeds) on this corrupted graph. Question: which score better separates original from inserted relationships?

---

## 4. Procedure

1. **Step 0:** characterize the graph (degrees, distances, isolation per fold).
2. **Truth:** download pcHi-C (authors' OSF deposit) and GTEx v8 (MD5s match the GLUE paper's README); build labels with the paper's rules.
3. **Split, folds, configs;** train 18 main fits on H100 MIG slices.
4. **Score and evaluate** against both truths, overall, by bin and within gene.
5. **Decoy graph** and 18 decoy fits (first 6 with seed 0, then seeds 1–2 added).
6. **Post hoc degree check** on the decoy subset.
7. **Canonical compliance** over all 36 runs; raw-count verification.

---

## 5. Results

### 5.1 Holding out 20% of edges does not hurt integration

Fold models differ from their matched full-graph model by less than ±0.02 on all 8 integration metrics, in every seed. So the held-out scores come from models that integrate as well as the standard one (FOSCTTM ≈ 0.04).

### 5.2 The in-sample score is saturated

| | In-sample | Held-out |
|---|---|---|
| Mean cosine of linked pairs | ≈ 0.75 | ≈ 0.30 |
| Spearman with paired metacell correlation | 0.30 | 0.45 |

Every edge is pulled equally hard (all weights are 1), so linked pairs end up uniformly similar.

### 5.3 eQTL (AUROC, scores averaged over 3 seeds)

| Stratum | n (positives) | Held-out | In-sample | Distance | Metacell corr. (paired) |
|---|---|---|---|---|---|
| Overall | 11,223 (1,692) | **0.580** | 0.483 | 0.670 | 0.604 |
| 0–2 kb | 1,347 (414) | 0.527 | 0.499 | 0.535 | 0.544 |
| 2–10 kb | 986 (214) | **0.555** | 0.456 | 0.492 | 0.585 |
| 10–50 kb | 2,578 (457) | **0.575** | 0.436 | 0.526 | 0.618 |
| 50–150 kb | 3,229 (420) | 0.548 | 0.442 | 0.548 | 0.593 |
| ≥ 150 kb | 3,083 (187) | 0.560 | 0.501 | 0.560 | 0.616 |
| Within gene | 476 genes | 0.634 | 0.401 | 0.653 | 0.656 |

Held-out minus in-sample [95% CI]: overall **+0.097 [+0.076, +0.119]**; within gene **+0.233 [+0.199, +0.266]**; 2–10 kb +0.099, 10–50 kb +0.139, 50–150 kb +0.106 (all CIs exclude 0). The sign is the same in every seed.

Held-out minus distance: +0.063 in 2–10 kb and +0.049 in 10–50 kb (CIs exclude 0); a tie elsewhere; −0.090 overall, because distance is informative across the whole range.

![eQTL AUROC](heldout_figures/step3_eqtl_auroc.png)

### 5.4 pcHi-C (≥ 10 kb)

| Stratum | Held-out | In-sample | Distance | Metacell corr. |
|---|---|---|---|---|
| Overall | 0.522 | 0.549 | 0.474 | 0.560 |
| Within gene | 0.544 | 0.503 | 0.327 | 0.527 |

Every score is close to chance, and distance is *anti*-informative (farther intronic peaks are more often pcHi-C-positive within a gene). On this graph, pcHi-C cannot decide between the scores.

### 5.5 Decoy test (3 seeds; every decoy has weight 1)

| Subset | Held-out minus in-sample AUROC [95% CI] |
|---|---|
| All 3,373 decoys, overall | +0.023 [+0.009, +0.038] |
| All decoys, within each distance bin | +0.002 to +0.026, every CI includes 0 |
| 347 decoys whose peak was already modelled, overall | −0.126 [−0.156, −0.099] |
| …of those, degree-matched (282 peaks with ≥ 2 links) | −0.024 [−0.055, +0.008] |
| Degree-1 peaks, all decoys (2,993) | +0.036 [+0.019, +0.051] |

The 347-decoy subset looked like a clear in-sample win. But 81% of those decoy peaks are linked to two or more genes, against 6% of original peaks, so the score was partly detecting **peak degree**. With degree matched, the gap mostly disappears (a residual −0.068 in 10–50 kb on 46 decoys). Edge weights cannot explain it, since every edge has weight 1.

### 5.6 Verdicts on the pre-registered predictions

| Prediction | Verdict | Evidence |
|---|---|---|
| P1: in-sample's advantage over distance shrinks within bins | **Not supported** | For eQTL there is no advantage to shrink: in-sample is below distance overall (−0.187) and in every bin |
| P2: held-out keeps signal beyond distance within bins | **Supported for eQTL (modest); inconclusive for pcHi-C** | Above chance in 3 of 5 bins; above distance in 2–10 and 10–50 kb |
| P3: held-out separates decoys better than in-sample | **Not supported within bins** | No within-bin difference excludes 0; small held-out advantage overall and within gene only |

---

## 6. What this means for the thesis

1. **On the thesis graph, GLUE's standard regulatory score is uninformative.** It is near chance for eQTL because every edge is pulled equally; it reports graph membership.
2. **Held-out scoring is the honest reading.** Removing each edge's own pull recovers a modest, real co-activity signal, about +0.10 AUROC overall and +0.23 within gene, consistently across seeds.
3. **It is not a regulatory oracle.** It beats distance only at 2–50 kb and does not beat a simple paired-cell correlation. For truly unpaired data, where no such correlation exists, it is still the better of the two GLUE scores.
4. **The decoy test is not decisive.** The external-truth comparison supports the "inflation" claim; the corruption test does not separate the scores within bins.
5. **The GLUE paper used a different graph** (150 kb distance-weighted). `exp/heldout-paper-graph` repeats this analysis there: the in-sample score then mostly echoes distance instead of graph membership.

---

## 7. Limitations and deviations

- **One dataset (PBMC);** the optional SHARE-seq internal check (step 5) was not run.
- **Universe = graph relationships** (gene body + promoter), not the paper's 150 kb window.
- **Decoys:** the strict design (an unlinked *modelled* peak at matched distance) was feasible for only 10% of relationships; the pool was widened to all ATAC peaks, so most decoy peaks are new vertices. One decoy draw shared by the 3 seeds. The 0–2 kb bin has no decoys.
- **Distant relationships are intronic,** so "distal" here does not mean enhancer.
- **pcHi-C behaves oddly** on this universe (distance anti-informative); conclusions rest mainly on eQTL.
- **`metacell_corr` differs from upstream** (CPM, 260 metacells from the RNA latent instead of 200 from PCA).
- **Feature selection used all cells** (HVGs chosen upstream before the split); identical for every score.
- `regulatory_inference` p-values were not computed here (they are in `exp/heldout-paper-graph`).

---

## 8. Reproducibility

### 8.1 Where everything is

| What | Where |
|---|---|
| Code, configs, result tables, compliance | `thesis_exp/heldout/` (`results/`, `results_summary.csv`, `config_check.json`, `counts_verification.json`) |
| Tests | `tests/thesis_exp/heldout/` |
| Figures | `docs/thesis_exp/heldout_figures/` |
| Working report and decisions log | `docs/thesis_exp/heldout_report.md` |
| Run outputs, truth downloads | `/scratch/paa40/glue_thesis_exp/heldout/outputs/` (not in git; back up to `/nearline/6001426/paa40/GLUE-20261214/experiments/`) |

### 8.2 Environment (Fir)

Wheelhouse venv per job (`requirements.txt`, `env.sh`); module `igraph/0.10.16` for `leidenalg`; `kent_tools/486` for liftOver. GPU: `--account=def-chauvec --gres=gpu:nvidia_h100_80gb_hbm3_1g.10gb:1`.

### 8.3 Commands, in order

```bash
cd thesis_exp/heldout
bash prepare_truth.sh                    # pcHi-C + GTEx downloads, liftOver, labels
python step0_characterize.py
python make_split.py
python step4_build_corrupt.py            # decoy graph
python make_configs.py main
python make_configs.py corrupt
sbatch --array=0-23%8 run_one.sh configs/grid.txt
PER_TASK=2 sbatch --array=0-5 run_one.sh configs/corrupt_seeds12.txt
sbatch run_post.sh RUNS main "0 1 2" 1000 both
python step4_degree.py
python config_check.py
python summarize.py
```

Each run writes `receipt.json`, `resolved_config.json` (with SHA-256), `pip_freeze.txt` and `module_list.txt` under `outputs/runs/<run>/`.

### 8.4 Checking a reproduction

- `config_check.json`: `compliant: true`.
- eQTL held-out minus in-sample should be positive overall (≈ +0.10) and within gene (≈ +0.23) in every seed.
- Fold-minus-full integration differences should stay within ±0.02.

### 8.5 Compute

8.2 GPU-hours (MIG slice-hours counted as full GPU-hours) of a 40-hour budget, including the 2.65-hour decoy extension.
