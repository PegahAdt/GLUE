# The redundancy certificate: are edge weights in GLUE's graph encoder learnable?

**Branch:** `exp/redundancy-certificate` (based on `master` at `5a30146`, scglue 0.4.1)
**Results commit:** `6e418f24` (code, configs, results and the agent's working report `docs/thesis_exp/redundancy_report.md`)
**Dataset:** SHARE-seq mouse skin (Ma et al., 2020), one model seed (0)
**Author:** Pegah Aryadoost (MSc thesis, Simon Fraser University). Experiment carried out with a Claude Code agent on the Fir cluster, December 2026.

This document is a self-contained explanation of the experiment: why it was run, exactly what was done, what was found, and how to reproduce it. The shorter working report with the full decisions log is `docs/thesis_exp/redundancy_report.md`. All numbers below come from that report and from the files under `thesis_exp/redundancy/results/`.

---

## 1. Summary

- **Question.** Earlier thesis work added learnable per-edge weights (gates) to GLUE's graph encoder (GATED-GLUE) and found no robust benefit. Is that because the weights are *mathematically unidentifiable*, i.e. the rest of the model can always undo any change to them?
- **Answer: mostly yes, with precise exceptions.**
  1. Removing message passing entirely and storing `R' = A₀R` reproduces the trained GLUE model to round-off (relative difference ~4×10⁻¹⁶). Message passing adds nothing that a plain embedding table can't represent.
  2. The reverse isn't always possible. On this graph the propagation matrix `A₀` is **exactly singular**, because of **85 isolated gene–peak pairs**. For each such pair, message passing forces the gene and the peak to have *identical* embeddings. So GLUE with message passing is a slightly *constrained* version of GLUE without it.
  3. Learnable gates can be absorbed exactly **whenever the gated matrix stays invertible**. Random gates (like learned ones) and all-zero gates were absorbed exactly. Uniform 0.5 gates and "10% of edges dropped" created singular blocks and could not be fully absorbed.
  4. The prediction that gate gradients vanish at a trained checkpoint was **not supported**. The early-stopped checkpoint isn't a stationary point, so gates still receive a systematic gradient.
  5. The latent space has an exact rotation symmetry for the likelihood terms; only the KL terms (diagonal posteriors) break it.
- **Corrected thesis statement:** *"In GLUE's graph encoder, the free vertex table R can absorb any change to the edge weights that leaves the propagation matrix invertible. On SHARE-seq, message passing is a reparameterization except that it forces identical embeddings for 85 isolated gene–peak pairs. The guidance graph therefore constrains the model mainly through the graph likelihood, not through message passing."*

> **Update, 15 December 2026.** The last sentence of the corrected statement is contradicted by a later experiment (`exp/graph-ablation-2x2`). With the graph likelihood switched off, message passing alone aligned RNA and ATAC as well as full GLUE on SHARE-seq and PBMC (FOSCTTM 0.056 / 0.050 / 0.037 vs 0.054 / 0.054 / 0.036). The results in this document still hold: message passing does not change *which models are reachable* (except for the 85 isolated pairs). But it changes *which model training reaches*, by coupling each gene's updates to its linked peaks from the zero initialization, and that implicit bias is enough to align the modalities. Replace the last sentence with: *"The guidance graph constrains the model through two partly redundant routes: the graph likelihood, and the implicit bias that message passing gives to training. It does not do so by restricting the set of reachable models."* Point 3 of Section 6 should be read the same way.

---

## 2. Background and motivation

### 2.1 How GLUE uses the guidance graph

GLUE (Cao & Gao, *Nature Biotechnology* 2022) integrates unpaired scRNA-seq and scATAC-seq data. It links the two modalities with a **guidance graph**: genes and ATAC peaks are vertices, and an edge connects a gene to a peak that overlaps its gene body or promoter. Every vertex also has a self-loop.

The graph enters the model in two places:

1. **The graph encoder** computes a feature embedding for every gene and peak:
   - `R` (`vrepr` in the code) is a **free learnable table**, one row of 50 numbers per vertex, initialized to zero.
   - `A₀` is the **propagation matrix**: the normalized edge weights times the edge signs, including self-loops. It is fixed.
   - The convolution mixes each vertex's row with its neighbours' rows: **H = A₀ R**.
   - Two linear heads turn H into the mean and spread of each feature embedding: `loc = W_μH + b_μ`, `std = softplus(W_σH + b_σ)`.
2. **The graph decoder (graph likelihood)** rewards a large dot product between the embeddings of every linked gene and peak, and a small one for randomly sampled non-edges.

The feature embeddings then act as the weights of the data decoders: a cell's predicted expression of a gene depends on the dot product between the cell embedding and that gene's embedding.

### 2.2 What earlier thesis experiments found

GATED-GLUE replaced each fixed edge weight in the encoder with a learnable gate in (0, 1). Across many experiments (J–N, M1–M4), the gates:
- gave no robust improvement in integration
- drifted little from their initial values
- were partly compensated by other parameters when changed
- had very noisy gradients

### 2.3 The hypothesis tested here

R is free. So if the model wants a particular H, it can choose R = A⁻¹H, provided A can be inverted. Changing the edge weights from A to A′ then changes nothing reachable: the model simply uses R′ = A′⁻¹AR. If that's true:
- the gates can't be determined from the data (they're **non-identifiable**)
- message passing itself is just a different way of storing the same numbers
- the graph can only constrain the model through the graph likelihood

**A small example.** Take one gene G and one peak P, linked by an edge, with one number per vertex:

```
h_G = 1.0·r_G + 0.5·r_P
h_P = 0.5·r_G + 1.0·r_P
```

If training wants h_G = 2 and h_P = 0, solving gives r_G = 2.667 and r_P = −1.333. Linked vertices can have completely different embeddings: R pre-compensates for the mixing. If the edge weight changes from 0.5 to 0.2, a different R (r_G = 2.083, r_P = −0.417) gives the same H and the same loss. The data can't tell which edge weight is "right".

The hypothesis depends on conditions that had to be checked, not assumed:
- **A must be invertible.** If two rows of A are identical, some H values can't be reached at all.
- **R must not be regularized.** With weight decay on R, large compensating values would cost something and the convolution would act as a real prior.
- **The loss must depend on the graph encoder only through `loc` and `std`.**

### 2.4 Two further predictions

- **Stationarity.** At a converged checkpoint, the expected gradient of the loss with respect to R is zero. Since `∂L/∂R = Aᵀ ∂L/∂H`, an invertible A forces `∂L/∂H` to be zero too, and the gate gradient `∂L/∂g_{s→t} = enorm · esgn · ⟨∂L/∂H_t, R_s⟩` would then also be zero on average. Prediction: the full-objective gate gradient is near zero, while the data-only part is not.
- **Rotation symmetry.** The likelihoods depend on cell and feature embeddings only through dot products, and the priors are isotropic. Rotating every embedding by the same orthogonal matrix should leave the likelihoods unchanged. Only the KL terms, through the diagonal posteriors, can break this. Consequence: individual latent axes carry no meaning; cosines and dot products do.

---

## 3. Experimental setup

### 3.1 Data

| Item | Value |
|---|---|
| Dataset | SHARE-seq mouse skin (Ma et al., 2020), mm10 |
| Cells | 32,231 per modality (paired measurements; pairing used only for evaluation) |
| Split | Thesis held-out split from Experiment J (split seed 8036221): **26,107 train / 2,901 validation / 3,223 test**. Copied into the branch as `thesis_exp/redundancy/split_shareseq.csv.gz` (SHA-256 `dd350716…dc24b`). Test cells are dropped before any computation and never evaluated. |
| Features | 2,000 highly variable genes, 45,464 peaks |
| Guidance graph | `guidance.graphml.gz` from the thesis SHARE-seq preparation (SHA-256 `4eb79675…95637`). GLUE's integration-benchmark recipe: `gene_region="combined"` (gene body + 2 kb promoter), `extend_range=0`. |
| Graph size | 47,464 vertices, 45,650 unique gene–peak pairs (91,300 directed non-self edges), 47,464 self-loops. Every weight and sign is 1. |
| Graph structure | 1,959 connected components (largest: 238 vertices); 100 genes with no peaks; **85 isolated gene–peak pairs**. Gene degree: median 12, max 237. Peak degree: 1 or 2. |

### 3.2 Model configuration: the canonical thesis configuration

All primary results use the thesis-wide canonical GLUE configuration, which is GLUE's own integration-benchmark recipe (`evaluation/workflow/scripts/run_GLUE.py` with the values in `evaluation/config/config.yaml`). It is implemented in `thesis_exp/redundancy/canonical.py`.

| Setting | Value |
|---|---|
| Preprocessing, RNA | `normalize_total` → HVG subset → `log1p` → `scale(max_value=10)` → PCA with 100 components. **Fitted on training cells only**; validation cells projected. |
| Preprocessing, ATAC | LSI (TF-IDF → log1p → randomized SVD), 100 components, `n_iter=15`. Fitted on training cells only. |
| Model | `latent_dim=50`, `h_depth=2`, `h_dim=256`, `dropout=0.2` |
| Optimization | `lam_graph=0.02`, `lam_align=0.05`, `lr=2e-3` (RMSprop), `neg_samples=10`, `val_split=0.1`, `data_batch_size=128` |
| Procedure | Two stages, as in `run_GLUE.py`: pretrain (alignment burn-in off) → estimate balancing weights (`resolution=1.0`, `cutoff=0.5`, `power=4.0`) → fine-tune from the pretrained model. Same seed in both stages. |

`thesis_exp/redundancy/config_check.json` records the checksums of every input actually loaded, the measured graph counts and weight distribution, and the resolved arguments of the real run. It reports `"compliant": true`.

### 3.3 Code changes

`scglue/models/sc.py`, `GraphEncoder`, gained two keyword arguments whose defaults reproduce upstream exactly:
- `message_passing=True`. When False, the convolution is skipped and `H = R`.
- `edge_gate=None`. When given, a per-directed-edge gate multiplies the normalized edge weight. Self-loops are not gated.

Three unit tests (`tests/thesis_exp/redundancy/test_graph_encoder_flags.py`) check that:
1. the defaults give exactly the upstream loss on fixed batches (`test_defaults_match_upstream_loss`)
2. an all-ones gate is the identity (`test_all_ones_gate_is_identity`)
3. the propagation matrix matches the convolution, and the certificate algebra holds on a small synthetic problem (`test_propagation_matrix_matches_conv_and_certificates`)

---

## 4. Procedure

### Step 0: Static audit of the code

Read the code to confirm the theory's preconditions:
- The optimizer is RMSprop built from `lr` and keyword arguments. `weight_decay` appears nowhere in `scglue/`, and nothing else regularizes `vrepr`.
- The graph encoder's output (`g2v`) is used only through its distribution (`loc`, `std`) in both `compute_losses` methods and in `encode_graph`. `vrepr` is referenced only inside `GraphEncoder`.
- `GraphConv` has no parameters.

**Result: all preconditions hold.**

### Step 1: Implement the two flags and their tests

See section 3.3.

### Step 2: Train the checkpoint

One GCN-GLUE model with the canonical configuration on the 26,107 training cells, seed 0, using a single H100 MIG slice (1g.10gb). Each of the two stages ran 27 epochs and restored epoch 25.

### Step 3: Build A₀ exactly as the convolution applies it

The sparse matrix was built with rows = target vertex and columns = source vertex: `A₀[t, s] = enorm · esgn`. Check: `A₀ @ R` matches the convolution's output to 5.0×10⁻⁷ relative in float32 and 7.2×10⁻¹⁶ in float64.

### Step 4: Invertibility

Each matrix (A₀ and every gated variant below) was LU-factorized in float64 (`scipy.sparse.linalg.splu`). Because the graph splits into small connected components, the exact **nullity** (the number of lost dimensions) was also computed per component by SVD. Reported: factorization success, nullity, the number of vertices in singular components, `min |diag(U)|` and a 1-norm condition estimate.

### Step 5: Certificates

**(a) No message passing.** Set `message_passing=False` and store `R′ = A₀R` in the table. This needs no inverse.

**(b) Gates.** For each gate setting g′, compute `R′ = A_{g′}⁻¹ A₀ R`, load g′ and R′, and compare with the original model. Four settings:
- all gates 0.5
- Uniform(0.05, 1) with seed 0, standing in for heterogeneous learned gates
- 10% of relationships set to 0, the rest 1
- all gates 0 (self-loops only)

For singular matrices, `R′` is the minimum-norm least-squares solution computed per component, and the vertices whose H can't be reached are counted.

**Comparison.** 20 fixed training minibatches in eval mode, with **matched randomness**: identical cell batches, graph samples and reparameterization noise in both models. Measured: the relative difference in `loc` and `std` over all vertices, the relative difference in every loss term on every batch, and `‖R′‖/‖R‖`.

**Pass criterion:** relative `loc`/`std` difference ≤ 10⁻⁵ in float32 (≤ 10⁻¹⁰ in float64), and loss differences at round-off level.

### Step 6 (optional): Training dynamics

From the checkpoint, continue training for 2 epochs (408 steps) two ways, with fresh optimizers and identical batches, dropout and noise: (A₀, R) and (I, A₀R). Track how far their `loc` drift apart. This shows that the same *reachable set* doesn't mean the same *training path*.

### Step 7: Stationarity of the gate gradient

At the checkpoint, attach an all-ones gate tensor with gradients enabled. Gradients are taken with respect to the gate value, not a logit, to avoid sigmoid saturation. Over K independent draws (minibatch, graph sample, noise), with no parameter updates, compute per-edge gradients of:
- (i) the full objective
- (ii) the data-only terms: the RNA and ATAC reconstruction likelihoods, with no graph terms

For every relationship, report:
- the mean, SD and signal-to-noise ratio `SNR = |mean| / (SD/√K)`
- the fraction of relationships with SNR > 3
- a null distribution from 50 random sign flips of the draws

Planned run: K = 200, eval mode. Added after the first result: K = 2,000 in eval and train mode, a check of the R gradient itself, and a noise-corrected effect size, the RMS of the true mean gradient estimated as `sqrt(mean(m² − sd²/K))`.

The per-relationship data-only mean gradient and its SNR are saved as `tension_score.parquet` (outputs folder, not in git).

### Step 8 (optional): Rotation symmetry

Draw a random orthogonal 50×50 matrix Q. Rotate the cell-embedding means and feature-embedding means by Q. Evaluate the graph, RNA and ATAC likelihoods at the means, and the KL terms, on 20 minibatches in float64. Do this twice: rotating the means only, and also rotating the posterior covariance and projecting it back to a diagonal.

---

## 5. Results

### 5.1 The checkpoint (validation cells, n = 2,901)

| MAP | NMI | cell-type ASW | omics ASW | graph connectivity | FOSCTTM ↓ | neighbor conservation | SAS |
|---|---|---|---|---|---|---|---|
| 0.757 | 0.640 | 0.555 | 0.890 | 0.935 | 0.056 | 0.376 | 0.448 |

These match the thesis's earlier GCN-GLUE results on this split, so the checkpoint is representative.

### 5.2 Invertibility

| Matrix | LU factorization | Nullity | Vertices in singular components | min abs diag(U) | Condition estimate |
|---|---|---|---|---|---|
| A₀ (no gates) | singular | **85** | 170 | – | – |
| Gates all 0.5 | singular | 84 | 446 | – | – |
| Gates Uniform(0.05, 1) | ok | 0 | 0 | 1.2×10⁻³ | 3.8×10⁵ |
| 10% of relationships dropped | singular | 101 | 232 | – | – |
| Gates all 0 (self-loops only) | ok | 0 | 0 | 6.5×10⁻² | 15.4 |

**Why A₀ is singular.** With unit weights, the gated matrix has the form `A_g = D^{-1/2}(I + gW)`, where W is the 0/1 gene–peak adjacency and D the degree matrix. A block is singular when `I + gW` has a zero eigenvalue, i.e. when W has eigenvalue −1/g.

- **An isolated gene–peak pair** has W eigenvalues ±1, so it is singular at g = 1, which is the ungated graph. Concretely, after normalization both rows are equal:
  ```
  h_G = 0.5·r_G + 0.5·r_P
  h_P = 0.5·r_G + 0.5·r_P      (determinant 0.5·0.5 − 0.5·0.5 = 0)
  ```
  so h_G = h_P for any R. In the trained checkpoint, all 85 isolated pairs indeed have **identical** gene and peak `loc` and `std` (maximum difference exactly 0).
- **A gene with n private peaks** (a star) has W eigenvalues ±√n, so it is singular at g = 1/√n. With g = 0.5 that means stars with 4 private peaks, which explains the all-0.5 failure.
- **Dropping 10% of edges** turns some genes with two peaks into isolated pairs, which raises the nullity from 85 to 101.

Because A₀ is block-diagonal by connected component, one singular block is enough to make the whole matrix singular. The rest of the graph is unaffected.

### 5.3 Certificates

| Case | Precision | loc rel. diff | std rel. diff | Max loss rel. diff | ‖R′‖/‖R‖ | Vertices with unreachable H | Pass |
|---|---|---|---|---|---|---|---|
| (a) no message passing | float64 | 3.6×10⁻¹⁶ | 1.1×10⁻¹⁶ | 2.8×10⁻¹⁶ | 2.42 | 0 | **yes** |
| (a) no message passing | float32 | 1.4×10⁻⁷ | 5.9×10⁻⁷ | 1.5×10⁻⁷ | 2.42 | 0 | **yes** |
| (b) Uniform(0.05, 1) | float64 | 1.3×10⁻¹⁴ | 9.4×10⁻¹⁴ | 2.8×10⁻¹⁶ | 14.70 | 0 | **yes** |
| (b) Uniform(0.05, 1) | float32 | 4.7×10⁻⁶ | 2.9×10⁻⁵ | 1.5×10⁻⁷ | 14.70 | 0 | no (precision only) |
| (b) all 0 | float64 | 3.6×10⁻¹⁶ | 2.2×10⁻¹⁶ | 3.6×10⁻¹⁶ | 4.44 | 0 | **yes** |
| (b) all 0 | float32 | 1.4×10⁻⁷ | 6.3×10⁻⁷ | 1.5×10⁻⁷ | 4.44 | 0 | **yes** |
| (b) all 0.5 | float64 | 0.22 | 0.48 | 2.3×10⁻⁴ | 1.81 | 446 | no |
| (b) 10% dropped | float64 | 0.12 | 0.68 | 1.6×10⁻⁴ | 1.61 | 48 | no |

**Reading the table:**
- **(a) passes exactly.** Any trained GCN-GLUE can be stored as a plain embedding table with no message passing. Message passing never adds representational power.
- **Random gates pass in float64.** The float32 miss (2.9×10⁻⁵ against a 10⁻⁵ limit) is a precision effect: the same case passes in float64 and its losses agree to round-off.
- **The singular cases fail, but only locally.** At most 446 of 47,464 vertices are affected, and the loss moves by about 10⁻⁴ relative. Whether that affects integration quality was not tested.

### 5.4 Training dynamics (step 6)

The two equivalent models start 1.4×10⁻⁷ apart (relative max `loc` difference). They are 0.17 apart at step 10 and 0.21 apart at step 408, about as far as each has moved from the checkpoint (0.18 and 0.22). Recorded training losses stay within 0.45% of each other. Same reachable models, different training paths: the parameterization changes how training moves. (One seed; the fresh optimizer state causes a large initial jump in both.)

Figure: `thesis_exp/redundancy/results/dynamics_canon_seed0/dynamics_loc_divergence.png`.

### 5.5 Stationarity (step 7)

Per relationship (n = 45,650); null from 50 sign flips.

| Run | Objective | Median SNR | SNR > 3 | Null median | Null SNR > 3 |
|---|---|---|---|---|---|
| K = 200, eval (planned) | full | 0.80 | 1.8% | 0.68 | 0.29% |
| K = 200, eval (planned) | data-only | 1.03 | 6.1% | 0.68 | 0.28% |
| K = 2,000, eval (added) | full | 1.57 | 21.8% | 0.68 | 0.27% |
| K = 2,000, eval (added) | data-only | 2.61 | 44.0% | 0.68 | 0.27% |
| K = 2,000, train (added) | full | 1.49 | 19.3% | 0.67 | 0.27% |
| K = 2,000, train (added) | data-only | 1.87 | 29.3% | 0.67 | 0.27% |

Noise-corrected size of the mean gradient:

| Run | Data-only RMS | Full RMS | Full / data-only | Correlation of means |
|---|---|---|---|---|
| K = 200, eval | 6.5×10⁻⁸ | 5.7×10⁻⁸ | 0.87 | 0.91 |
| K = 2,000, eval | 6.6×10⁻⁸ | 5.8×10⁻⁸ | 0.88 | 0.90 |
| K = 2,000, train | 5.6×10⁻⁸ | 5.5×10⁻⁸ | 0.98 | 0.89 |

**Interpretation:**
- The full-objective gate gradient is **not** near zero. It is 87–98% the size of the data-only gradient and points in nearly the same direction (correlation about 0.9). The graph terms don't cancel the data pull.
- **This doesn't contradict the algebra.** The premise, a stationary R, isn't met: 16.2% (eval) and 14.3% (train) of R's entries have SNR > 3 at K = 2,000. The checkpoint was early-stopped on validation loss, so it isn't a true optimum. Whether gate gradients vanish when training runs to convergence was not tested.
- With K = 200 draws, the gradients look almost like noise (1.8% significant). That partly explains why earlier thesis experiments found gate gradients "noisy": with too few draws, real signal is hard to detect.
- `tension_score.parquet` holds the data-only mean gradient per relationship. Since data and graph gradients aren't in balance at this checkpoint, it should **not** be read as an equilibrium "data versus prior" tension.

### 5.6 Rotation symmetry (step 8)

| Term | Rotate means only (max rel. change) | Also re-diagonalize covariance (max rel. change) |
|---|---|---|
| Graph / RNA / ATAC likelihood at the means | ≤ 4×10⁻¹⁶ | ≤ 4×10⁻¹⁶ |
| Graph KL | 0 | 17.5% decrease |
| RNA KL | 3×10⁻¹⁶ | 40.3% decrease |
| ATAC KL | 3×10⁻¹⁶ | 30.4% decrease |

The likelihoods are exactly rotation-invariant. A KL term against N(0, I) depends on the means only through their norm, so rotating them changes nothing. It changes only when the rotated covariance is forced back to diagonal form. The absolute changes are small (mean −4.1×10⁻⁴, −2.1×10⁻³ and −6.8×10⁻⁵). So the rotation symmetry is broken only weakly: **individual latent axes are not meaningful, while dot products and cosines are.** (NLLs under sampling from the re-diagonalized posterior were not evaluated, so this isn't a full ELBO comparison.)

### 5.7 Verdicts on the pre-registered predictions

| Prediction | Verdict | Evidence |
|---|---|---|
| Certificates pass for every gate setting, with finite condition numbers | **Not supported as stated** | Pass for random and all-zero gates; fail for all-0.5 and 10%-dropped (singular). Certificate (a), which needs no inverse, passes. |
| Full-objective gate gradient near the null at the checkpoint | **Not supported** | 19–22% of relationships significant at K = 2,000, against 0.27% for the null |
| Data-only gate gradient clearly above the null | **Supported** | 6.1% (K = 200); 29–44% (K = 2,000) |
| Likelihoods unchanged under rotation | **Supported** | ≤ 4×10⁻¹⁶ |
| KL changes small but nonzero | **Partly supported** | Zero for rotated means; 17–40% relative (small absolute) after re-diagonalization |

### 5.8 Sensitivity: an earlier, non-canonical checkpoint

The first checkpoint predates the thesis's canonical-configuration rule. It used Experiment J's input preprocessing and a different fine-tune seed. **Every pass/fail above is identical for it**, and its stationarity size ratios are 0.85–0.89. Its validation metrics: MAP 0.751, FOSCTTM 0.058. Its rows are labelled `expJ_noncanonical` in `results_summary.csv`.

---

## 6. What this means for the thesis

1. **Why learned encoder gates failed.** Wherever the gated matrix is invertible, which includes the heterogeneous gates learned in practice, R can exactly undo any gate setting. The data therefore can't determine the gates. This explains why gates stayed near their initialization, why other parameters compensated for changes, and why frozen gates did as well as trainable ones.
2. **Message passing is (almost) a reparameterization.** GCN-GLUE can represent nothing that a plain embedding table can't. Its only extra effect on what's reachable is to force identical embeddings for isolated gene–peak pairs (85 on SHARE-seq).
3. **Where the graph acts.** Since the encoder barely constrains the model, the guidance graph's influence must come mainly from the **graph likelihood** (which pairs count as positives), plus the training-path effects shown in step 6. That motivates moving any learned edge reliability into the likelihood rather than the encoder.
4. **Gradients are informative but not decisive.** Gates do receive a systematic gradient at an early-stopped checkpoint, but it mostly mirrors the data-reconstruction pull. It is not a signal that separates reliable from unreliable edges.
5. **Interpretation of embeddings.** Because of the rotation symmetry, use rotation-invariant summaries (cosines, Gram matrices, or axes defined after an explicit rotation such as varimax) rather than raw latent coordinates.

---

## 7. Limitations and deviations

- **One dataset, one model seed.** The nullity counts are specific to this graph. The singularity mechanism applies to any unit-weight graph with isolated pairs or small symmetric stars.
- **Reachability is not optimization.** The certificates show which models are reachable, not which ones training finds (see step 6).
- **Exploratory additions.** The K = 2,000 runs, train mode, the R-gradient check and the effect-size analysis were added after seeing the K = 200 result. Treat them as exploratory.
- **Integration impact of singular blocks** was not tested.
- **Convergence** was not tested: whether gate gradients vanish when training continues to a true optimum.
- **Rule deviation:** the smoke-test training was resubmitted three times (one more than the agreed limit of two), each time for a different, fixed cause. No full run failed.
- **Environment pins:** scglue 0.4.1 needed `pandas<3`, `anndata==0.11.4`, `scanpy==1.11.5` and `zarr<3` on the cluster's 2025 wheelhouse. `igraph` 0.11.9 was built from PyPI because no wheel was available.

---

## 8. Reproducibility

### 8.1 Where everything is

| What | Where |
|---|---|
| Code, configs, small results, this report | Branch `exp/redundancy-certificate` on `PegahAdt/GLUE` (public) and `PegahAdt/GLUE-archive` (private) |
| Large outputs (checkpoints, `tension_score.parquet`, logs) | `/scratch/paa40/glue_thesis_exp/redundancy/outputs/` on Fir (temporary), and a verified backup at `/nearline/6001426/paa40/GLUE-20261214/experiments/redundancy_scratch_20261214.tar.gz` (SHA-256 `abb00865b73138ced8f5f661b64c75a6a70b59df4b0e9bcf64e508dbf3a734c3`, 194 files) |
| Input data (read-only) | `/project/6001426/paa40/GlUE_Exp/GLUE/evaluation/shareseq_ma2020/data/` (`rna_prepared.h5ad`, `atac_prepared.h5ad`, `guidance.graphml.gz`). Checksums in `config_check.json` |
| Split | `thesis_exp/redundancy/split_shareseq.csv.gz` (in the branch) |
| Package versions | `thesis_exp/redundancy/results/pip_freeze.txt`, `module_list.txt` |

### 8.2 Environment (Alliance Fir cluster)

`thesis_exp/redundancy/slurm/env.sh` builds a fresh virtualenv inside each Slurm job:

```bash
module load StdEnv/2023 python/3.12.4 scipy-stack/2025a arrow/19.0.1
virtualenv --no-download $SLURM_TMPDIR/env && source $SLURM_TMPDIR/env/bin/activate
pip install --no-index "pandas<3" "anndata==0.11.4" "scanpy==1.11.5" "zarr<3" torch pyro-ppl pytorch-ignite \
    muon pybedtools tensorboardX pynvml sparse dill parse pytest
pip install --no-index --find-links <wheel dir> igraph leidenalg     # igraph 0.11.9 wheel built from PyPI
pip install --no-index --no-deps -e <repo>
```

On another system, install the same versions from `pip_freeze.txt` (Python 3.12) and install this repository in editable mode.

### 8.3 Paths to adjust

`thesis_exp/redundancy/configs/base.json` holds absolute paths for:
- the input data (`data.*`)
- the output root (`out_root`)
- the checkpoint path in each analysis config

On a new system, edit these. `run_cpu.sbatch` and `run_gpu.sbatch` also contain the Slurm account (`def-chauvec`), the GPU request (`nvidia_h100_80gb_hbm3_1g.10gb`) and the log path.

### 8.4 Commands, in order

Run from the repository root. GPU steps use `run_gpu.sbatch`; everything else runs on CPU via `run_cpu.sbatch` (or directly, in an activated environment).

```bash
S=thesis_exp/redundancy/slurm
C=thesis_exp/redundancy/configs

# 0. Unit tests (CPU, seconds)
python -m pytest tests/thesis_exp/redundancy -q

# 1. Canonical preprocessing (fit PCA/LSI on training cells; writes canonical_inputs/)
sbatch -J prep  $S/run_cpu.sbatch -m thesis_exp.redundancy.canonical        --config $C/train_canon_seed0.json

# 2. Train the canonical checkpoint (GPU, ~20 min on a 1g.10gb MIG slice)
sbatch -J train $S/run_gpu.sbatch -m thesis_exp.redundancy.train_checkpoint --config $C/train_canon_seed0.json

# 3. Compliance proof (writes thesis_exp/redundancy/config_check.json)
python -m thesis_exp.redundancy.config_check --config $C/train_canon_seed0.json

# 4. Analyses (CPU)
sbatch -J cert  $S/run_cpu.sbatch -m thesis_exp.redundancy.certify      --config $C/certify_canon_seed0.json
sbatch -J stat  $S/run_cpu.sbatch -m thesis_exp.redundancy.stationarity --config $C/stationarity_canon_seed0.json
sbatch -J statE $S/run_cpu.sbatch -m thesis_exp.redundancy.stationarity --config $C/stationarity_canon_seed0_K2000_eval.json
sbatch -J statT $S/run_cpu.sbatch -m thesis_exp.redundancy.stationarity --config $C/stationarity_canon_seed0_K2000_train.json
sbatch -J rot   $S/run_cpu.sbatch -m thesis_exp.redundancy.rotation     --config $C/rotation_canon_seed0.json
sbatch -J dyn   $S/run_cpu.sbatch -m thesis_exp.redundancy.dynamics     --config $C/dynamics_canon_seed0.json

# 5. Effect sizes and summary table
OUT=/scratch/paa40/glue_thesis_exp/redundancy/outputs
python -m thesis_exp.redundancy.effect_size --root $OUT
python -m thesis_exp.redundancy.summarize   --root $OUT
```

For a quick end-to-end test, use the `*_canon_smoke.json` configs in place of the `*_seed0.json` configs. The `*_expJ.json` configs reproduce the non-canonical sensitivity runs. Each run writes a `receipt.json` (commit, config hash, timing, hardware) next to its outputs.

Runtime: about 0.74 GPU-hours in total for the two trainings (canonical plus sensitivity). The analyses take minutes each on 4 CPU cores, except the K = 2,000 stationarity runs (about 15 minutes each).

### 8.5 Checking a reproduction

- **`config_check.json`:** the input checksums and graph counts must match (`"compliant": true`).
- **Determinism:** seeds are fixed, but GPU training isn't bit-for-bit deterministic. Validation metrics should be within normal seed noise of section 5.1.
- **Algebraic results** (sections 5.2, 5.3, 5.6) don't depend on training details. The nullity of A₀ (85) depends only on the graph and must match exactly. The certificate (a) differences must be at round-off level.

### 8.6 File map

| File | Purpose |
|---|---|
| `scglue/models/sc.py` | `GraphEncoder` with `message_passing` and `edge_gate` flags |
| `thesis_exp/redundancy/canonical.py` | Canonical preprocessing and two-stage training |
| `thesis_exp/redundancy/train_checkpoint.py` | Trains and evaluates the checkpoint |
| `thesis_exp/redundancy/config_check.py` | Writes `config_check.json` |
| `thesis_exp/redundancy/core.py` | Shared helpers: config loading, propagation matrix, matched-randomness batches |
| `thesis_exp/redundancy/certify.py` | Steps 3–5: A₀, invertibility, certificates |
| `thesis_exp/redundancy/dynamics.py` | Step 6 |
| `thesis_exp/redundancy/stationarity.py` | Step 7 |
| `thesis_exp/redundancy/effect_size.py` | Noise-corrected gradient sizes |
| `thesis_exp/redundancy/rotation.py` | Step 8 |
| `thesis_exp/redundancy/evaluate.py` | The 8 integration metrics on validation cells |
| `thesis_exp/redundancy/summarize.py` | Builds `results_summary.csv` |
| `thesis_exp/redundancy/configs/` | One JSON per run (`base.json` holds shared settings) |
| `thesis_exp/redundancy/results/` | Small per-run outputs: CSV/JSON tables, receipts, figure |
| `thesis_exp/redundancy/slurm/` | `env.sh`, `run_cpu.sbatch`, `run_gpu.sbatch` |
| `tests/thesis_exp/redundancy/` | Unit tests |
| `docs/thesis_exp/redundancy_report.md` | The agent's working report with the full decisions log |
