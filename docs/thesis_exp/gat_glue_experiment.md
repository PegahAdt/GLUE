# GAT-GLUE: replacing GLUE's fixed graph convolution with signed, prior-weighted graph attention

**Branch:** `GAT_GLUE` (GLUE v0.2.0, upstream commit `38726c5`, plus commit `71e1517`, 28 July 2026)
**Datasets:** 10x Multiome PBMC (250 / 2,000 / 8,000 cells per modality) and SHARE-seq mouse skin (full data)
**Author:** Pegah Aryadoost (MSc thesis, Simon Fraser University). Runs on the Alliance Fir cluster, summer 2026.

This document explains the GAT-GLUE architecture, why it was tried, how it was evaluated and what was found. The branch holds the **implementation**; the evaluation outputs were produced on Fir and are summarized in the thesis research record (*Consolidated thesis research record*, 13 Dec 2026, sections "PBMC matched architecture comparison", "PBMC larger subsets and latent dimension" and "Initialization sensitivity and SHARE-seq architecture"). Numbers below come from that record unless marked otherwise. Experiment manifests and run scripts for these comparisons are preserved on `integration/thesis-release-candidate` (`experiments/pbmc/gat_comparison/`, `gat_tuning/`, `latent_dimensions/`, `experiments/shareseq/architecture_comparison/`).

---

## 1. Summary

- **Idea.** GLUE mixes each gene's and peak's embedding with its graph neighbours using **fixed** weights. GAT-GLUE lets the model **learn** how much each neighbour contributes, per edge, while starting from the prior edge weights.
- **Implementation.** A single-head, signed graph-attention layer (`SignedPriorGraphAttention`) and a `GATGraphEncoder` that replaces GLUE's `GraphConv`. Everything else (cell encoders, decoders, graph likelihood, adversarial alignment, training procedure) is unchanged. Selected with `--graph-encoder gat`.
- **Results (matched hyperparameters).**
  - **PBMC 250 cells:** GAT has the best FOSCTTM (0.179 vs GCN 0.225) and NMI.
  - **PBMC 2,000 cells:** GAT is slightly better on FOSCTTM (0.045 vs 0.048) and cell ASW, slightly worse on MAP and mixing.
  - **PBMC 8,000 cells:** the architectures converge; GAT is slightly worse on most metrics (FOSCTTM 0.038 vs 0.036).
  - **SHARE-seq full data (one seed):** GAT is slightly worse on MAP, FOSCTTM and neighbour conservation, better on mixing.
  - **Cost:** 2–4.6× slower than GCN on PBMC and ≈ 10.5× slower on SHARE-seq.
- **Verdict.** Metric-specific gains at small cell numbers, no robust general advantage, and a large runtime cost.

---

## 2. Background and motivation

### 2.1 GLUE's graph encoder

GLUE keeps a free embedding row `r_j` for every gene and peak (the table `R`, initialized to zero) and computes each vertex's representation as a fixed weighted sum over its incoming edges, including a self-loop:

h_i = Σ_j s_ji · p̃_ji · r_j,  with p̃_ji = w_ji / √d_i

where `s` is the edge sign (+1 here), `w` the prior weight (1 on the thesis graph) and `d_i` the weighted in-degree of vertex `i`. The weights never change during training.

### 2.2 Why attention

The guidance graph is a noisy prior: many gene–peak links are not real regulatory relationships. A fixed encoder treats all of them alike. Graph attention (Veličković et al., 2018) learns per-edge mixing coefficients from the vertices' own representations, so the model could, in principle, down-weight unhelpful links. The hypothesis: learned mixing improves integration, especially when the data alone are weak (few cells).

---

## 3. The architecture

For each directed edge j → i (code: `scglue/models/nn.py`, `SignedPriorGraphAttention`):

1. **Transform:** `h_i = W r_i` (W is a learned 50×50 matrix).
2. **Score:** `e_ji = LeakyReLU(aᵀ [h_i ‖ h_j])` with learned vector `a` and slope 0.2.
3. **Add the prior:** logit = `e_ji + log w_ji`.
4. **Normalize:** softmax over all incoming edges of `i` → `α_ji`.
5. **Aggregate:** `p_i = Σ_j s_ji · α_ji · h_j`.

The encoder (`scglue/models/sc.py`, `GATGraphEncoder`) keeps GLUE's free table `R` (zero-initialized) and its mean and standard-deviation heads. The prior weight enters only through `log w`, so it acts as a starting bias that attention can override. The runner (`evaluation/workflow/scripts/run_GLUE.py`) adds `--graph-encoder {gcn,gat}` and `--gat-negative-slope`.

**Two properties worth knowing:**
- **At initialization it is a plain average.** `a` starts at zero, so `e = 0` and `α_ji = w_ji / Σ_k w_ki`. On the thesis graph (all weights 1) each vertex starts as the mean of itself and its neighbours. GCN instead sums with 1/√d scaling.
- **It is slow by construction.** The per-target softmax splits the edges into one group per vertex and loops over the groups in Python on every forward pass. With 15,205 (PBMC) or 47,464 (SHARE-seq) vertices, this dominates runtime.

---

## 4. Experimental design

### 4.1 Matched PBMC comparison

- **Data:** 10x Multiome PBMC, the GLUE benchmark subsamples of 250, 2,000 and 8,000 cells per modality; 3 subsamples (subsample seeds 0–2), model seed 0.
- **Settings identical across GCN, GAT and GATED:** latent 50, PCA/LSI 100, 2 hidden layers of 256, dropout 0.2, `lam_graph=0.02`, `lam_align=0.05`, `lr=0.002`, 10 negative samples, RMSprop; GAT with 1 head and slope 0.2.
- **Graph:** the benchmark's gene-body + promoter graph (15,205 vertices, 13,493 pairs, weights 1).
- **Evaluation:** the GLUE benchmark's metrics on all cells of each subsample (transductive), plus runtime.

### 4.2 Latent-dimension sweep

d = 16, 32, 50, 64, 100 at 2,000 and 8,000 PBMC cells, one subsample (seed 0) per setting.

### 4.3 SHARE-seq full data

All 32,231 cells; one seed; d = 50; plus a 12-dimension sweep (16 to 1,024).

### 4.4 GAT tuning (separate)

A one-factor screen on PBMC varying learning rate (0.0005, 0.001), `lam_graph` (0.01, 0.05), `lam_align` (0.03, 0.08, 0.10) and LeakyReLU slope (0.05, 0.10, 0.40); 97 of 100 requested targets completed. **Not** an identical-hyperparameter comparison.

---

## 5. Results

### 5.1 Matched PBMC comparison (means over 3 subsamples)

| Metric | 250 GCN | 250 GAT | 2,000 GCN | 2,000 GAT | 8,000 GCN | 8,000 GAT |
|---|---|---|---|---|---|---|
| MAP ↑ | 0.712 | **0.727** | **0.872** | 0.860 | **0.875** | 0.863 |
| NMI ↑ | 0.668 | **0.704** | **0.824** | 0.822 | **0.832** | 0.818 |
| Cell ASW ↑ | 0.503 | **0.512** | 0.592 | **0.606** | 0.609 | **0.620** |
| Batch ASW ↑ | **0.928** | 0.913 | **0.931** | 0.901 | **0.898** | 0.871 |
| Graph conn. ↑ | 0.904 | **0.921** | **0.981** | 0.973 | **0.972** | 0.958 |
| FOSCTTM ↓ | 0.225 | **0.179** | 0.048 | **0.045** | **0.036** | 0.038 |
| Neighbour cons. ↑ | 0.141 | **0.153** | **0.261** | 0.242 | **0.301** | 0.284 |
| Runtime (h) | **0.70** | 1.56 | **0.41** | 1.62 | **0.47** | 2.17 |

(GATED-GLUE, the third architecture in this comparison, is reported on the `GATED_GLUE` branch.)

### 5.2 Latent dimension, 8,000 PBMC cells (one subsample)

| d | GCN FOSCTTM | GAT FOSCTTM | GCN MAP | GAT MAP |
|---|---|---|---|---|
| 16 | 0.058 | 0.044 | 0.857 | 0.852 |
| 32 | 0.037 | 0.038 | 0.868 | 0.860 |
| 64 | 0.046 | 0.037 | 0.877 | 0.864 |
| 100 | 0.037 | 0.037 | 0.880 | 0.868 |

(From the metric files committed on `GATED_GLUE`, `evaluation/dimension_sweep/metrics_8000_runs/`. Per the release-candidate audit, the fresh GCN dimension runs used this GAT code in GCN mode.) Higher dimensions generally raise MAP; FOSCTTM shows no monotonic pattern, and with one run per setting differences of ~0.01 are within run-to-run noise.

### 5.3 SHARE-seq full data (one seed, d = 50)

| Metric | GCN | GAT |
|---|---|---|
| MAP ↑ | **0.741** | 0.728 |
| NMI ↑ | **0.665** | 0.658 |
| FOSCTTM ↓ | **0.050** | 0.051 |
| Neighbour cons. ↑ | **0.340** | 0.304 |
| Batch ASW ↑ | 0.945 | **0.954** |
| SAS ↑ | 0.875 | **0.923** |
| Runtime (h) | **0.75** | 7.89 |

### 5.4 Tuned GAT

The best tuned settings improved selected metrics (for example 250-cell MAP 0.749 and FOSCTTM 0.170; 8,000-cell FOSCTTM 0.034). Because GCN was not tuned in the same way, these do not show that GAT is better.

---

## 6. What this means for the thesis

1. **Attention helps most when data are scarce.** At 250 cells GAT improves FOSCTTM by 0.046 and NMI by 0.037. With 2,000 or more cells the advantage disappears or reverses.
2. **No robust general advantage.** Across sizes and datasets, gains are metric-specific, and GAT tends to mix modalities more strongly while keeping each modality's own neighbourhoods less well.
3. **Runtime is a real cost:** up to 10× on SHARE-seq, mostly from the per-vertex Python loop in the softmax. A vectorized scatter-softmax would remove most of it.
4. **Interpretation of attention weights.** The December 2026 redundancy and ablation experiments showed that, for fixed mixing weights, the free table `R` can absorb most changes to them, while the mixing still shapes training. GAT's weights depend on `R` itself, so that exact result does not transfer, but the same caution applies: learned attention values should not be read as regulatory importance without held-out validation.

---

## 7. Limitations

- **Few replicates:** 3 subsamples with one model seed (PBMC); one seed (SHARE-seq); one run per dimension.
- **Transductive evaluation** on all cells, as in the GLUE benchmark.
- **GLUE v0.2.0** base, not the scglue 0.4.1 used by the December 2026 experiments.
- **Results live outside this branch:** the branch has code only; metrics were produced on Fir and are summarized in the thesis record. The release-candidate audit records that the historical GAT Snakemake binding is broken (`integration/thesis-release-candidate`, `THESIS_EXPERIMENTS.md`).
- **Single head**, no multi-head or edge-feature variants tested.

---

## 8. Reproducibility

### 8.1 Files on this branch

| What | Where |
|---|---|
| Attention layer | `scglue/models/nn.py` (`_incoming_edge_softmax`, `SignedPriorGraphAttention`) |
| Encoder | `scglue/models/sc.py` (`GATGraphEncoder`) |
| Wiring of raw weights | `scglue/models/glue.py`, `scglue/models/scglue.py` (`ewt` passed to the encoder) |
| Runner flags | `evaluation/workflow/scripts/run_GLUE.py` (`--graph-encoder`, `--gat-negative-slope`) |

### 8.2 Running one GAT fit

Install this branch's `scglue` (for example `pip install -e .` in a GLUE v0.2.0 environment), then from `evaluation/`:

```bash
python workflow/scripts/run_GLUE.py \
  --input-rna <rna.h5ad> --input-atac <atac.h5ad> -p <sub.graphml.gz> \
  -d 50 --alt-dim 100 --hidden-depth 2 --hidden-dim 256 --dropout 0.2 \
  --lam-graph 0.02 --lam-align 0.05 --neg-samples 10 -s 0 \
  --graph-encoder gat --gat-negative-slope 0.2 \
  --train-dir <out> --output-rna <out>/rna_latent.csv \
  --output-atac <out>/atac_latent.csv --output-feature <out>/feature_latent.csv \
  --run-info <out>/run_info.yaml
```

`--graph-encoder gcn` gives the original GLUE encoder from the same code.

### 8.3 Full comparisons

Use the manifests and the dry-run launcher on `integration/thesis-release-candidate`:

```bash
python3 -B experiments/launch.py --list
python3 -B experiments/launch.py pbmc_dimensions --dry-run --task 27
```
