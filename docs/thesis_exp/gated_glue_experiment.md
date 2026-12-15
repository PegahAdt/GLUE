# GATED-GLUE: learnable per-edge gates in GLUE's graph encoder

**Branch:** `GATED_GLUE` (GLUE v0.2.0, upstream commit `38726c5`, plus 8 commits, 6 Aug – 29 Sep 2026; tip `ead6471`)
**Datasets:** 10x Multiome PBMC (250 / 2,000 / 8,000 cells per modality); SHARE-seq mouse skin (full data)
**Author:** Pegah Aryadoost (MSc thesis, Simon Fraser University). Runs on the Alliance Fir cluster, August–September 2026.

This document explains the GATED-GLUE architecture, why it was built, the experiments run with it on this branch, their results and how to repeat them. The branch holds the implementation, its mathematical note (`docs/gated_glue_implementation_math.tex`), unit tests, run scripts and the compact 8,000-cell dimension-sweep metrics. Other outputs were produced on Fir; their numbers come from the thesis research record (*Consolidated thesis research record*, 13 Dec 2026) and are marked as such.

---

## 1. Summary

- **Idea.** Give every directed gene–peak edge in GLUE's graph encoder its own learnable gate between 0 and 1, so the model can turn down links it does not need. If the learned gates are meaningful, they would both improve integration and point to the useful regulatory links.
- **Implementation.** `EdgeGatedGraphConv` multiplies each edge's normalized weight by a sigmoid gate, without renormalizing; self-loops stay at 1. Selected with `--graph-encoder gated`, with `--gate-init` (default 0.95) and an optional retention penalty `--lam-keep` (default 0).
- **Experiments on this branch.**
  1. PBMC architecture benchmark (GCN vs GAT vs GATED at 250 / 2,000 / 8,000 cells)
  2. Latent-dimension sweep (d = 16–100)
  3. Gate-initialization sensitivity (gates 0.50–0.99)
  4. Bounded tuning, Stage A (designed and submitted; metrics never collected)
  5. Learned-edge analysis (script only; results external)
- **Results.**
  - **No robust advantage over GCN.** GATED improves some metrics at some sizes (for example graph connectivity +0.039 at 250 cells, NMI +0.016 at 2,000) and loses others; at 8,000 cells the three architectures converge (FOSCTTM 0.036–0.038).
  - **Gates barely move.** Final gates stay close to their starting value (mean 0.936 from 0.95; 0.532 from 0.50).
- **Later explanation (other branches).** The December 2026 experiments showed why: whenever the gated propagation matrix stays invertible, the free vertex table can absorb any change to the gates exactly (`exp/redundancy-certificate`), so the data cannot identify the gate values, although the encoder still shapes training (`exp/graph-ablation-2x2`).

---

## 2. Background and motivation

### 2.1 GLUE's encoder

GLUE gives every gene and peak a free embedding row `r_j` (table `R`, zero-initialized) and mixes each vertex with its neighbours using fixed weights:

h_i = Σ_j s_ji · n_ji · r_j,  with n_ji = w_ji / √d_i

(`s` edge sign, `w` prior weight, `d_i` weighted in-degree; self-loops included).

### 2.2 The hypothesis

The guidance graph links each gene to every peak overlapping its gene body or promoter; many of those links are not regulatory. A static, per-edge gate `g_ji ∈ (0, 1)` lets training attenuate individual messages:

h_i = Σ_j g_ji · s_ji · n_ji · r_j

If unhelpful links get small gates, integration could improve, and the gate values would rank links by usefulness. Unlike attention (`GAT_GLUE`), the gates are global parameters, not computed from the representations.

---

## 3. The architecture

| Component | Behaviour |
|---|---|
| Gate parameters | One logit θ per **directed non-self-loop** edge (26,986 on the PBMC graph; 91,300 on SHARE-seq); g = sigmoid(θ); θ₀ = logit(gate_init) |
| Self-loops | Fixed gate 1, no parameter |
| Propagation | `message = r[source] · (sign · enorm · gate)`, summed at the target (`nn.py`, `EdgeGatedGraphConv`) |
| Normalization | The original `enorm` is kept; **no renormalization after gating**, so lowering a gate weakens exactly that message |
| Retention penalty | L_keep = λ_keep · Σ_e (1 − g_e)², added to the loss; λ_keep = 0 in the main comparisons |
| Graph decoder | Unchanged: it still reconstructs the full supplied graph, including gated-down edges |
| Topology identity | Gates are tied to directed edge identity; the encoder refuses a different topology after configuration (`sc.py`, `GatedGraphEncoder`) |

`docs/gated_glue_implementation_math.tex` derives these equations and maps each to the code. `tests/models/test_gated_graph.py` checks the forward pass, gradient flow, topology handling and the two-stage lifecycle.

---

## 4. Experiments and results

### 4.1 PBMC architecture benchmark

**Design.** The GLUE benchmark subsamples at 250, 2,000 and 8,000 cells per modality (subsample seeds 0–2, model seed 0), the benchmark gene-body graph (15,205 vertices, 13,493 pairs, weights 1), and identical settings for all three encoders: latent 50, PCA/LSI 100, 2 × 256 hidden, dropout 0.2, `lam_graph=0.02`, `lam_align=0.05`, `lr=0.002`, 10 negative samples; GATED with gate_init 0.95 and λ_keep 0. Metrics on all cells of each subsample (transductive), as in the GLUE benchmark. Scripts: `evaluation/run_10x_gated_subsamples.sh` (targets in `gated_10x_subsample_targets.txt`), `run_10x_gated_full_reference.sh` (full-data reference for feature consistency).

**Results** (means over 3 subsamples; thesis record):

| Metric | 250 GCN | 250 GATED | 2,000 GCN | 2,000 GATED | 8,000 GCN | 8,000 GATED |
|---|---|---|---|---|---|---|
| MAP ↑ | 0.712 | 0.720 | 0.872 | 0.871 | 0.875 | 0.875 |
| NMI ↑ | 0.668 | 0.659 | 0.824 | **0.840** | 0.832 | 0.827 |
| Cell ASW ↑ | 0.503 | 0.505 | 0.592 | 0.592 | 0.609 | 0.616 |
| Batch ASW ↑ | 0.928 | 0.924 | 0.931 | 0.926 | 0.898 | 0.898 |
| Graph conn. ↑ | 0.904 | **0.943** | 0.981 | 0.989 | 0.972 | 0.973 |
| FOSCTTM ↓ | 0.225 | **0.197** | **0.048** | 0.050 | **0.036** | 0.037 |
| Neighbour cons. ↑ | 0.141 | 0.146 | 0.261 | 0.262 | 0.301 | 0.300 |
| Runtime (h) | 0.70 | 0.74 | 0.41 | 0.43 | 0.47 | 0.51 |

GAT-GLUE's columns are on the `GAT_GLUE` branch. On SHARE-seq full data (one seed, d = 50) GATED was marginally ahead of GCN on NMI, connectivity, FOSCTTM (0.049 vs 0.050) and neighbour conservation (0.344 vs 0.340), by amounts within run-to-run noise.

### 4.2 Latent-dimension sweep

**Design.** d = 16, 32, 50, 64, 100 for each encoder at 2,000 and 8,000 cells, one subsample (seed 0), single model seed. The 50-dimensional runs reuse the benchmark models. Scripts in `evaluation/dimension_sweep/` (`run_dimension_train_array.sbatch`, `run_8000_metrics.sbatch`, collectors and report generators); state in `state.yaml`.

**Results at 8,000 cells** (committed on this branch, `evaluation/dimension_sweep/metrics_8000_runs/`):

| d | GCN MAP | GATED MAP | GCN FOSCTTM | GATED FOSCTTM | GCN neighbour cons. | GATED neighbour cons. |
|---|---|---|---|---|---|---|
| 16 | 0.857 | 0.857 | 0.058 | 0.062 | 0.272 | 0.272 |
| 32 | 0.868 | 0.867 | 0.037 | 0.040 | 0.284 | 0.287 |
| 64 | 0.877 | 0.876 | 0.046 | 0.039 | 0.300 | 0.301 |
| 100 | 0.880 | 0.880 | 0.037 | 0.036 | 0.309 | 0.311 |

Higher dimensions raise MAP and neighbour conservation for both encoders; FOSCTTM has no consistent trend; GCN and GATED stay within about 0.005 of each other except at d = 64 FOSCTTM, a single-run difference. The 2,000-cell Stage A selection found all five dimensions non-dominated for every architecture. (GCN rows in this sweep were run with the GAT branch's GCN mode.)

### 4.3 Gate-initialization sensitivity

**Design.** Five initial gates (0.50, 0.70, 0.90, 0.95, 0.99) × three cell numbers (250, 2,000, 8,000) × three subsamples = 45 configurations (9 reused, 36 new). Scripts in `evaluation/gate_init_sensitivity/`.

**Results** (thesis record):

| Initial gate | Mean final gate | Mean median gate | Mean % of gates below 0.5 |
|---|---|---|---|
| 0.50 | 0.532 | 0.536 | 39.9% |
| 0.70 | 0.707 | 0.716 | 4.0% |
| 0.90 | 0.885 | 0.898 | 1.0% |
| 0.95 | 0.936 | 0.948 | 0.9% |
| 0.99 | 0.985 | 0.990 | 0.3% |

Final gates stay close to where they started, especially for large starting values. The ranking of edges is therefore determined largely by initialization and small drifts, not by a clear separation of useful and useless links.

### 4.4 Bounded tuning, Stage A (incomplete)

**Design** (`evaluation/gated_tuning_design.md`). Fix the matched GLUE settings and tune only gate_init ∈ {0.50, 0.75, 0.90, 0.95, 0.99} and λ_keep ∈ {0, 1e-5, 1e-4} on the 2,000-cell subsample 0: 15 configurations, 14 new (0.95 / 0 reused). Because the retention penalty is an unnormalized sum over 26,986 gates (6,746.5 at gate_init 0.50; 2.7 at 0.99), only tiny λ_keep values keep it comparable to the VAE loss. Feature consistency deferred to finalists, each with its own matched full-data reference.

**Status.** Array 54050745 was submitted and pending (`gated_tuning_state.yaml`); metrics were never collected and Stage B was never designed. No tuning results exist.

### 4.5 Learned-edge analysis

`evaluation/extract_gated_edge_analysis.py` extracts gate values from ten trained GATED models to ask which prior edges are down-weighted and how stable gates are across subsamples. Its outputs are not on this branch. The later SHARE-seq 192-run stability study (on `integration/thesis-release-candidate`) found same-initialization cross-seed rank correlations near 0.98 but rankings that diverge across initializations.

---

## 5. What this means for the thesis

1. **Static gates do not give a robust integration advantage** over the original encoder; gains are metric- and size-specific.
2. **Gate values are not interpretable as regulatory importance.** They stay near initialization, and the December 2026 redundancy experiment shows why: whenever the gated propagation matrix stays invertible, any change to the gates can be absorbed exactly by the free table `R` (shown for random and all-zero gates on SHARE-seq), so the data cannot identify them. Exceptions occur only where gating makes the matrix singular.
3. **The encoder still matters for training.** `exp/graph-ablation-2x2` shows that message passing alone aligns the modalities by shaping training. So gates can change results without carrying identifiable meaning, which fits the small, inconsistent differences above.
4. **The thesis's later mechanistic work** (Experiments A–N and M1–M4 in the research record) built on this branch's implementation to diagnose gate learning: tiny, noisy gate gradients dominated by cell mini-batch noise; flat per-gate loss landscapes; frozen uniform gates performing as well as or better than trainable ones on seven of eight metrics.

---

## 6. Limitations

- **Few replicates:** 3 subsamples × 1 model seed for the benchmark; single runs in the dimension sweep.
- **Transductive evaluation,** as in the GLUE benchmark.
- **GLUE v0.2.0** base, not the scglue 0.4.1 used in December 2026.
- **Most outputs are not in git** (`evaluation/RESULTS_README.md` lists their Fir locations under `/project/6001426/paa40/GlUE_Exp/GLUE_GATED/`). Numbers marked "thesis record" could not be recomputed from this branch.
- **Tuning incomplete;** retention penalty effects untested.
- **The decoder ignores gates,** so a gated-down edge is still rewarded by the graph likelihood. Gating therefore cannot remove a link's influence entirely.

---

## 7. Reproducibility

### 7.1 Files on this branch

| What | Where |
|---|---|
| Gated aggregation | `scglue/models/nn.py` (`EdgeGatedGraphConv`) |
| Gated encoder, keep loss, diagnostics | `scglue/models/sc.py` (`GatedGraphEncoder`), `scglue/models/glue.py`, `scglue/models/scglue.py` |
| Runner | `evaluation/workflow/scripts/run_GLUE.py` (`--graph-encoder`, `--gate-init`, `--lam-keep`; two-stage fit; writes `gate_diagnostics.yaml`) |
| Tests | `tests/models/test_gated_graph.py` |
| Mathematical note | `docs/gated_glue_implementation_math.tex` |
| Benchmark scripts | `evaluation/run_10x_gated_{subsamples,full_reference}.sh`, `smoke_train_10x_gated.sh`, `collect_*` |
| Dimension sweep | `evaluation/dimension_sweep/` (scripts, `state.yaml`, `metrics_8000_runs/`) |
| Gate-init sensitivity | `evaluation/gate_init_sensitivity/` |
| Tuning design | `evaluation/gated_tuning_design.md`, `gated_tuning_state.yaml`, `run_gated_tuning_stage{A,B}*.sbatch` |
| Edge analysis | `evaluation/extract_gated_edge_analysis.{py,sbatch}` |
| Where outputs live on Fir | `evaluation/RESULTS_README.md` |

### 7.2 One GATED fit

In a GLUE v0.2.0 environment with this branch installed, from `evaluation/`:

```bash
python workflow/scripts/run_GLUE.py \
  --input-rna <rna.h5ad> --input-atac <atac.h5ad> -p <sub.graphml.gz> \
  -d 50 --alt-dim 100 --hidden-depth 2 --hidden-dim 256 --dropout 0.2 \
  --lam-graph 0.02 --lam-align 0.05 --neg-samples 10 -s 0 \
  --graph-encoder gated --gate-init 0.95 --lam-keep 0 \
  --train-dir <out> --output-rna <out>/rna_latent.csv \
  --output-atac <out>/atac_latent.csv --output-feature <out>/feature_latent.csv \
  --run-info <out>/run_info.yaml --require-converge
```

Note: this runner's argparse default for `--lam-align` is 0.02; pass 0.05 explicitly to match the GLUE benchmark configuration.

### 7.3 Tests

```bash
pytest tests/models/test_gated_graph.py
```

### 7.4 Full experiments

The manifests and dry-run launcher for these studies are on `integration/thesis-release-candidate` (`experiments/pbmc/gated_comparison/`, `latent_dimensions/`, `gate_initialization/`, `gated_tuning/`, `learned_edge_analysis/`).
