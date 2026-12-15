# Held-out edge scoring on the GLUE paper's own graph: does the regulatory score survive distance control?

**Branch:** `exp/heldout-paper-graph` (built on `exp/heldout-edge-scoring`, from `master` at `5a30146`, scglue 0.4.1)
**Results commit:** `cb494a9` (graph builder, decoys, configs, result tables, figures, compliance record and the agent's working report `docs/thesis_exp/heldout_papergraph_report.md`)
**Dataset:** 10x Multiome PBMC (human); the paper's 150 kb distance-weighted guidance graph; 42 fits (24 main with 4 seeds, 18 decoy with 3 seeds)
**Author:** Pegah Aryadoost (MSc thesis, Simon Fraser University). Experiment carried out with a Claude Code agent on the Fir cluster, December 2026.

**This is a side analysis with a non-canonical graph by design.** Every other thesis experiment uses the canonical gene-body graph. Here the graph is deliberately the one the GLUE paper used for its regulatory case study, so the paper's claim is tested in its own setting. Everything else (cells, split, counts, preprocessing, training) is canonical.

---

## 1. Summary

- **Question.** In the GLUE paper's regulatory graph, edge weights fall with distance, and positive edges are sampled in proportion to weight during training. Does GLUE's in-sample regulatory score then measure co-activity, or largely reproduce the distance prior? And does a held-out score do better?
- **Answers.**
  1. **The in-sample score echoes the prior.** Its Spearman correlation with edge weight is **0.647** overall (0.673 within gene), against **0.105** (0.160) for the held-out score.
  2. **Against eQTL, the in-sample score never beats distance.** Distance alone: 0.651. In-sample: 0.634 (a tie overall, −0.017 [−0.036, +0.004]) and **below distance in all four bins**. Held-out: 0.589 overall; beats distance only in 2–10 kb.
  3. **Within distance bins, the held-out score beats the in-sample score** in three of four eQTL bins (+0.112, +0.072, +0.044) and ties in the farthest, with the same sign in all 4 seeds.
  4. **The paper's significance test calls almost nothing:** 73 of 31,642 eQTL-eligible pairs at q < 0.05, all at promoters, and in that bin called pairs are *less* often eQTL-positive (−0.112 [−0.199, −0.020]).
  5. **pcHi-C is weak for every score** (AUROC 0.52–0.59), with distance anti-informative.
  6. **A cleaner decoy test** (peaks permuted between genes, distance and weight kept) shows both scores carry real co-activity signal (0.60–0.61 overall); held-out wins clearly at promoters (+0.12), in-sample slightly in the far bins (−0.02 to −0.03).
- **Consequence.** In its own setting, the paper's regulatory score does not add information beyond distance. Most of what it shows is the distance prior that was built into the graph.

---

## 2. Background and motivation

### 2.1 Why the paper's graph differs from the thesis graph

| Property | Paper's regulatory graph | Thesis canonical graph |
|---|---|---|
| Recipe | promoter (TSS + 2 kb upstream) to every peak within 150 kb | gene body + 2 kb promoter (`extend_range=0`) |
| Edge weight | (d_kb + 1)^−0.75: ≈ 0.44 at 2 kb, ≈ 0.03 at 100 kb | all 1 |
| Used for | the paper's regulatory inference case study | the paper's integration benchmark, and all thesis experiments |

On the thesis graph (`exp/heldout-edge-scoring`), the in-sample score was uniformly high: it reported graph membership. On the paper's graph, edges differ in weight, so the question becomes whether the score reports **weight**, which is just distance.

### 2.2 Why weight could leak into the score

In scglue 0.4.1, positive edges for the graph likelihood are sampled with probability proportional to their weight. A 2 kb edge (weight ≈ 0.44) is therefore sampled about 14 times as often as a 100 kb edge (≈ 0.03), and its two embeddings are pulled together more often. A higher in-sample cosine for close pairs is then expected **whatever the data say**.

### 2.3 What would count as real regulatory signal

A score adds information beyond the prior only if it beats distance **within** distance ranges, where distance has little left to offer. The held-out score, computed by a model that never saw the pair, cannot inherit the pair's weight directly.

---

## 3. Experimental setup

### 3.1 Graph

Built exactly as the paper's `experiments/RegInf/s01_preprocessing.py` (`d_prior`):
1. `promoters = genes.strand_specific_start_site().expand(2000, 0)`
2. `window_graph(promoters, peaks, 150000)`, with weight `dist_power_decay(|d|)` = (d_kb + 1)^−0.75 (reproduced to 2.2 × 10⁻¹⁶)
3. Keep vertices reachable from the modelled genes, add reverse edges and self-loops of weight 1, all signs +1

Result: 32,618 vertices (2,000 genes, 30,618 peaks), **38,769 gene–peak pairs**, median 17 per gene (0–75), weights 0.023–1.000 (median 0.043). 94 genes have no peak within 150 kb. Pairs per bin: 0–2 kb 2,013; 2–10 kb 2,582; 10–50 kb 10,637; 50–150 kb 23,537. **No pcHi-C or eQTL information was added to the graph**, which would leak the truth.

### 3.2 Gene sets

- **Primary:** the 2,000 canonical HVGs (as in every thesis experiment).
- **Secondary:** genes with both pcHi-C and eQTL coverage, a stand-in for the paper's `d_highly_variable` (the paper also required Cicero coverage, not available here). Conclusions are unchanged.

### 3.3 Cells, training and scores

- Cells, split (7,801 / 866 / 964), raw counts, training-fit preprocessing and the two-stage training are canonical (`config_check.json`: compliant, with the graph listed as the intentional deviation).
- **Folds:** 5 folds of gene–peak edges, stratified by gene and distance bin (sizes 7,752–7,755).
- **Fits:** 5 folds + full graph × seeds 0–3 = 24 main fits (4 seeds, as in the paper); decoy graph 5 folds + full × seeds 0–2 = 18.
- **Scores:** `S_insample` (full model), `S_heldout` (fold model that excluded the pair, averaged over seeds), `distance`, `metacell_corr` (paired baseline), `random`. All 38,769 pairs are scored.
- **Truth and statistics:** as in `exp/heldout-edge-scoring` (GTEx v8 whole-blood eQTL, blood pcHi-C, pairs under 10 kb excluded for pcHi-C; 1,000 bootstrap resamples over genes).

### 3.4 `regulatory_inference`

Run on the 4 full-graph models as the paper does: mean cosine over models, null from permuted feature embeddings, `alternative="greater"`, FDR-corrected.

### 3.5 Decoy test

The strict decoy (an unlinked peak at matched distance) **cannot exist** here: every peak within 150 kb of a promoter is already linked. Instead 25% of relationships (9,692) had their peaks **permuted between genes** within the same chromosome and distance bin. Each decoy keeps the distance and weight of the relationship it replaced, and every peak keeps its degree, so weight, distance and degree carry no information about decoy status. The distance score's AUROC of 0.50 confirms the design worked.

---

## 4. Procedure

1. Build the distance graph (`build_graph.py`) and verify the weight formula.
2. Build the decoy graph (`build_decoy.py`).
3. Write configs (`make_configs.py`); train 24 main and 18 decoy fits, two per array task.
4. Score and evaluate (`run_post.sh`, `evaluate_paper.py`), including `regulatory_inference`.
5. Compliance record (`config_check.py`) and report (`make_report.py`).

---

## 5. Results

### 5.1 Integration is unaffected by the bigger graph

| Graph | Model | FOSCTTM | MAP |
|---|---|---|---|
| Distance graph | full (4 runs) | 0.044 | 0.889 |
| Distance graph | folds (20 runs) | 0.046 | 0.887 |
| Decoy graph | full / folds | 0.048 | 0.885 / 0.887 |
| Canonical graph (reference) | full | 0.038 | 0.889 |

Fold models match their full models within ±0.02 on every metric, so the score comparisons are not confounded by a broken embedding.

### 5.2 Prior echo: correlation with edge weight

| Score | Overall | Within gene | 0–2 kb | 2–10 kb | 10–50 kb | 50–150 kb |
|---|---|---|---|---|---|---|
| In-sample | **+0.647** | +0.673 | +0.212 | +0.396 | +0.433 | +0.247 |
| Held-out | +0.105 | +0.160 | +0.132 | +0.015 | +0.021 | +0.051 |
| Metacell corr. | +0.196 | +0.174 | +0.128 | +0.032 | +0.080 | +0.082 |

The in-sample score tracks the weight about 6 times as strongly as the held-out score, and more strongly than a correlation measured from paired cells.

![Prior echo](heldout_papergraph_figures/pg_prior_echo.png)

### 5.3 eQTL (primary gene set; AUROC [95% CI])

| Stratum | n (pos.) | Held-out | In-sample | Distance | Metacell corr. |
|---|---|---|---|---|---|
| Overall | 31,642 (3,979) | 0.589 | 0.634 | **0.651** | 0.597 |
| 0–2 kb | 1,620 (461) | **0.558** | 0.445 | 0.545 | 0.557 |
| 2–10 kb | 2,143 (460) | **0.548** | 0.477 | 0.493 | 0.574 |
| 10–50 kb | 8,831 (1,435) | **0.590** | 0.546 | 0.561 | 0.580 |
| 50–150 kb | 19,048 (1,623) | 0.568 | 0.569 | 0.579 | 0.571 |
| Within gene | 652 genes | 0.643 | 0.666 | 0.693 | 0.638 |

Paired differences [95% CI]:

| Stratum | Held-out − in-sample | In-sample − distance | Held-out − distance |
|---|---|---|---|
| Overall | −0.044 [−0.061, −0.030] | −0.017 [−0.036, +0.004] | −0.061 |
| 0–2 kb | **+0.112 [+0.068, +0.159]** | −0.100 [−0.132, −0.067] | +0.013 |
| 2–10 kb | **+0.072 [+0.029, +0.108]** | −0.017 | **+0.055 [+0.002, +0.102]** |
| 10–50 kb | **+0.044 [+0.025, +0.061]** | −0.015 | +0.029 |
| 50–150 kb | −0.000 [−0.011, +0.009] | −0.010 | −0.010 |

**How to read this.** Overall, in-sample looks better than held-out (0.634 vs 0.589) only because it inherits the distance prior, and distance is informative across the whole 150 kb range. Inside each bin, where distance has little to offer, the in-sample score falls below distance and below the held-out score.

![eQTL AUROC](heldout_papergraph_figures/pg_eqtl_auroc.png)

### 5.4 pcHi-C (≥ 10 kb)

| Stratum | Held-out | In-sample | Distance | Metacell corr. |
|---|---|---|---|---|
| Overall | 0.536 | 0.525 | 0.476 | 0.591 |
| 10–50 kb | 0.541 | 0.551 | 0.509 | 0.586 |
| 50–150 kb | 0.537 | 0.544 | 0.496 | 0.599 |

All scores are weak, and distance is below chance, so "beating distance" here says little. The paired metacell correlation is the strongest pcHi-C score.

### 5.5 `regulatory_inference`

| Gene set | eQTL pairs called at q < 0.05 | Where | Positive rate, called vs not (in that bin) |
|---|---|---|---|
| Primary | 73 of 31,642 | all in 0–2 kb | 0.178 vs 0.290 (−0.112 [−0.199, −0.020]) |
| Paper-like | 68 | all in 0–2 kb | 0.191 vs 0.287 (−0.095 [−0.186, +0.003]) |

No pcHi-C-eligible pair is called. The permutation null is built from all 32,618 feature embeddings, and real cosines of distant pairs sit inside it. In the one bin where the test fires, it is anti-informative.

### 5.6 Decoy test (3 seeds; distance AUROC 0.50 in every bin, confirming the design)

| Stratum | Held-out | In-sample | Held-out − in-sample |
|---|---|---|---|
| Overall | 0.614 | 0.603 | +0.011 [+0.004, +0.017] |
| 0–2 kb | 0.735 | 0.612 | **+0.123 [+0.078, +0.165]** |
| 2–10 kb | 0.675 | 0.699 | −0.024 [−0.056, +0.009] |
| 10–50 kb | 0.634 | 0.668 | −0.034 [−0.047, −0.022] |
| 50–150 kb | 0.588 | 0.612 | −0.024 [−0.029, −0.018] |

Both scores detect permuted peaks well above chance, so both carry co-activity information. The pattern holds within degree-1 and degree-≥2 peaks, so peak degree does not explain it here.

### 5.7 The brief's interpretation table

| Possible outcome | Observed? |
|---|---|
| In-sample and held-out both beat distance | **No** (eQTL) |
| In-sample beats distance only overall, not within bins; held-out ≈ distance | **Closest match**, except that in-sample only ties distance overall |
| Held-out > in-sample within bins | **Yes** in three of four eQTL bins |
| In-sample > held-out | Only in aggregate, explained by the prior echo |

---

## 6. What this means for the thesis

1. **GLUE's standard regulatory score mostly repeats the graph it was given.** On the thesis graph (all weights 1), it reports graph membership. On the paper's graph (distance weights), it reports distance. In neither case does it beat simple distance against eQTL.
2. **Held-out scoring removes most of the echo** and recovers modest signal, strongest near promoters. It still does not beat distance overall.
3. **The paper's significance filter adds nothing** on this graph and, where it fires, selects slightly worse pairs.
4. **Careful wording.** This replicates the paper's setting with scglue 0.4.1, the thesis's 2,000 HVGs and one dataset. It shows that the score does not survive distance control here; it does not show the paper's figures were computed incorrectly.

---

## 7. Limitations and deviations

- **Not an exact replication:** scglue 0.4.1, the 2,000 canonical HVGs (the paper used a 6,000-gene coverage-restricted set; the secondary set approximates it without Cicero coverage), PBMC only.
- **Decoy design changed:** permutation between genes instead of unlinked peaks (the strict design is impossible on this graph). One decoy draw shared by the 3 seeds.
- **Distance bins stop at 150 kb**, since the graph does.
- **`regulatory_inference` only on full models;** a held-out p-value would need a per-fold null.
- **pcHi-C labels are weakly separable** for every score.
- **Feature selection used all cells** (HVGs chosen upstream before the split); identical for every score.

---

## 8. Reproducibility

### 8.1 Where everything is

| What | Where |
|---|---|
| Graph and decoy builders, configs, evaluation | `thesis_exp/heldout_papergraph/` |
| Result tables | `thesis_exp/heldout_papergraph/results/` (`metrics`, `diffs`, `decoy_*`, `graph_summary.json`, `decoy_summary.json`) |
| Compliance record | `thesis_exp/heldout_papergraph/config_check.json` |
| Shared training, scoring and label code | `thesis_exp/heldout/` |
| Figures | `docs/thesis_exp/heldout_papergraph_figures/` |
| Working report and decisions log | `docs/thesis_exp/heldout_papergraph_report.md` |
| Run outputs | `/scratch/paa40/glue_thesis_exp/heldout_papergraph/` (not in git; back up to `/nearline/6001426/paa40/GLUE-20261214/experiments/`) |

Graph SHA-256 (distance graph): `e5f57a254071d507…` (full value in `config_check.json`); decoy graph `95d2fc52a5251dc2…`.

### 8.2 Commands, in order

```bash
cd thesis_exp/heldout_papergraph
python build_graph.py
python build_decoy.py
python make_configs.py
PER_TASK=2 sbatch --array=0-11%8 ../heldout/run_one.sh configs/main.txt
PER_TASK=2 sbatch --array=0-8%8  ../heldout/run_one.sh configs/decoy.txt
sbatch run_post.sh main  "0 1 2 3" 1000
sbatch run_post.sh decoy "0 1 2"   1000
python config_check.py
python make_report.py
```

The truth files are prepared once by `thesis_exp/heldout/prepare_truth.sh` (see `exp/heldout-edge-scoring`).

### 8.3 Checking a reproduction

- In-sample Spearman with edge weight should be ≈ 0.65; held-out ≈ 0.10.
- Distance AUROC on the decoy test should be ≈ 0.50 in every bin.
- Held-out minus in-sample (eQTL) should be positive in the 0–2, 2–10 and 10–50 kb bins in every seed.

### 8.4 Compute

10.4 GPU-hours (MIG slice-hours counted as full GPU-hours) of the 40-hour budget.
