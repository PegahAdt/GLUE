# Thesis release candidate: what it contains and what each experiment found

**Branch:** `integration/thesis-release-candidate` (GLUE v0.2.0 lineage; tip `a92f473`, 24 November 2026)
**Author:** Pegah Aryadoost (MSc thesis, Simon Fraser University).

This branch is not a single experiment. It consolidates the thesis's summer–autumn 2026 work (the GAT, normalized-GAT and GATED encoders; the PBMC and SHARE-seq studies; the graph-perturbation controls) into one tree, with an experiment registry, manifests, provenance records and a dry-run launcher. This document explains why it exists, how it is organized, and, for each experiment family it indexes, the motivation, design and result. Results come from the thesis research record (*Consolidated thesis research record*, 13 Dec 2026), because run outputs are on Fir, not in git. For details of each architecture, see the reports on the individual branches (`GLUE_Reproduction`, `GAT_GLUE`, `GAT_NORM_GLUE`, `GATED_GLUE`, `GATED_PBMC_GRAPH_EXPERIMENTS`).

The December 2026 experiments (`exp/*` branches) are **not** in this tree: they were built from `master` (scglue 0.4.1), a different code lineage.

---

## 1. Why this branch exists

By November 2026 the thesis code was spread over several branches and worktrees, each importing its own copy of `scglue`. That made it hard to see which code produced which result, and impossible to import two architectures in one process. This branch:
- keeps the original GLUE package unchanged at the root (`scglue/`) as the GCN baseline
- stores each research variant as an isolated, pinned package under `implementations/` (`gat/`, `gat_normalized/`, `gated/`, plus a `gated_pbmc/` runner)
- records every experiment's design as a manifest and config under `experiments/`, with a shared planner (`experiments/launch.py`) that defaults to dry-run
- preserves frozen pipelines, source hashes and historical scripts (`evaluation/`, `provenance/`, `historical/`)
- documents what is and is not verified (`README.md`, `REPRODUCIBILITY.md`, `THESIS_EXPERIMENTS.md`, `docs/research/VALIDATION.md`)

It is a **proposed** landing branch. Repository consistency is checked; GPU reproduction is not.

---

## 2. Layout

| Directory | Contents |
|---|---|
| `scglue/` | Original GCN-GLUE (v0.2.0 baseline, `38726c5`), unchanged |
| `implementations/` | Pinned GAT, normalized-GAT and GATED packages, each with its own runner; select one per process via `PYTHONPATH` |
| `experiments/` | One directory per experiment (`pbmc/…`, `shareseq/…`) with `README.md`, `config.json`, `manifest.csv`; shared planner and templates in `common/` |
| `evaluation/` | Shared metrics, graph utilities, preserved study pipelines (SHARE-seq architecture and gate stability, PBMC graph controls, GAT tuning) |
| `provenance/` | Source fingerprints, implementation versions, integration decisions |
| `historical/` | The original reproduction recipes and eight 250-cell metric files; factored workflow history |
| `results/README.md`, `evaluation/RESULTS_README.md` | Index of external result files and figures |
| `docs/` | Upstream docs plus the GATED implementation note and research documentation |

---

## 3. The experiments, one by one

Each entry: **why**, **design**, **result**. "Thesis record" marks numbers taken from the 13 Dec 2026 research record.

### 3.1 Original GLUE reproduction (`historical/reproduction/`, `experiments/pbmc/historical_smoke/`)

- **Why:** confirm that unmodified GLUE runs on Fir and reproduces the benchmark workflow.
- **Design:** paper's settings; 10x PBMC, 250 cells, subsample seeds 0–7.
- **Result:** FOSCTTM 0.210 ± 0.003, MAP 0.713 ± 0.023 (8 runs; files in `historical/reproduction/metrics/`). See the `GLUE_Reproduction` branch report.

### 3.2 PBMC architecture comparison (`experiments/pbmc/{gcn,gat,gated}_comparison/`)

- **Why:** does learned attention (GAT) or static per-edge gating (GATED) beat GLUE's fixed graph convolution?
- **Design:** GLUE benchmark subsamples at 250 / 2,000 / 8,000 cells, 3 subsamples, model seed 0, identical hyperparameters.
- **Result (thesis record, FOSCTTM, GCN / GAT / GATED):** 250 cells 0.225 / 0.179 / 0.197; 2,000 cells 0.048 / 0.045 / 0.050; 8,000 cells 0.036 / 0.038 / 0.037. Metric-specific gains, mostly at 250 cells; convergence at 8,000; GAT 2–4.6× slower.

### 3.3 GAT tuning (`experiments/pbmc/gat_tuning/`, `gat_manual_search/`)

- **Why:** check whether GAT was handicapped by GCN's hyperparameters.
- **Design:** one-factor screen of learning rate, `lam_graph`, `lam_align` and LeakyReLU slope (97 of 100 targets completed); an adaptive search was planned only.
- **Result (thesis record):** selected improvements (250-cell MAP 0.749, FOSCTTM 0.170; 8,000-cell FOSCTTM 0.034), not an identical-hyperparameter comparison.

### 3.4 Normalized-prior GAT (`experiments/pbmc/normalized_gat/`)

- **Why:** give attention the GCN's normalized weights instead of raw weights.
- **Result:** no results located. Under GLUE's default normalization this variant is mathematically identical to GAT (see the `GAT_NORM_GLUE` report).

### 3.5 PBMC latent dimensions (`experiments/pbmc/latent_dimensions/`)

- **Why:** is d = 50 limiting any architecture?
- **Design:** d = 16, 32, 50, 64, 100 at 2,000 and 8,000 cells, single seed; 30 conditions (six 50D references reused).
- **Result:** higher d generally raises MAP and neighbour conservation; no monotonic FOSCTTM trend; at d = 100 and 8,000 cells FOSCTTM is 0.037 / 0.037 / 0.036 (GCN / GAT / GATED).

### 3.6 PBMC gate initialization (`experiments/pbmc/gate_initialization/`) and bounded tuning (`gated_tuning/`, `gated_stage_b_plan/`)

- **Why:** do GATED's results or learned gates depend on the starting gate value? Can tuning gate_init and the retention penalty help?
- **Design:** 5 initial gates × 3 cell numbers × 3 subsamples (45 configs); tuning Stage A, 15 configs at 2,000 cells.
- **Result (thesis record):** final gates stay near their start (mean 0.532 from 0.50; 0.936 from 0.95). Stage A was trained but its metrics were never collected; Stage B was never designed.

### 3.7 PBMC learned-edge analysis (`experiments/pbmc/learned_edge_analysis/`)

- **Why:** which prior edges get down-weighted, and are gates stable across subsamples?
- **Design:** read-only analysis of ten trained GATED models (`evaluation/extract_gated_edge_analysis.py`).
- **Result:** generated reports are not in the repository.

### 3.8 SHARE-seq architecture comparison and dimensions (`experiments/shareseq/architecture_comparison/`, `full_data_dimensions/`, `matched_cell_subsampling/`)

- **Why:** repeat the architecture comparison on a larger, different dataset.
- **Design:** full SHARE-seq (32,231 cells), one seed, d = 50; a 12-dimension sweep (16–1,024) per architecture; matched cell subsets of 8,000 / 16,000 / 24,000 cells.
- **Result (thesis record, d = 50):** FOSCTTM 0.050 / 0.051 / 0.049 and MAP 0.741 / 0.728 / 0.738 (GCN / GAT / GATED); GAT runtime 7.9 h vs 0.75 h. Dimensions: MAP and neighbour conservation improve into intermediate d, while NMI and SAS degrade at the top. The matched-subset evaluation is incomplete (GAT metrics only, no GCN metrics located).

### 3.9 SHARE-seq gate stability, 192 runs (`experiments/shareseq/gate_stability/`, `evaluation/shareseq_gate_stability/`)

- **Why:** are GATED's learned gates reproducible across seeds, initializations and dimensions?
- **Design:** 16 latent dimensions (16–4,096) × gate_init 0.25 / 0.50 / 0.75 / 0.95 × 3 seeds; λ_keep 0; full data.
- **Result (thesis record):**

| d | MAP | FOSCTTM | Neighbour cons. | SAS |
|---|---|---|---|---|
| 16 | 0.717 | 0.053 | 0.283 | 0.931 |
| 128 | 0.746 | 0.046 | 0.356 | 0.874 |
| 512 | 0.755 | 0.044 | 0.371 | 0.825 |
| 1,024 | 0.754 | 0.052 | 0.359 | 0.649 |
| 1,536 | 0.716 | 0.110 | 0.335 | 0.607 |
| 4,096 | 0.559 | 0.473 | 0.213 | 0.389 |

  Same-initialization cross-seed gate rank correlations are near 0.98 at small-to-moderate d, but rankings and values diverge across initializations; very large d increases gate suppression and destroys integration. Figures: `results/README.md` lists the gate-distribution, suppression, reproducibility, Jaccard and consensus PDFs.

### 3.10 PBMC graph perturbation (`experiments/pbmc/gated_graph_perturbation/`, `gcn_graph_subsampling/`, `gcn_graph_randomization/`)

- **Why:** how much does integration depend on the guidance graph, and is GATED more robust than GCN?
- **Design:** original, 75 / 50 / 25 / 10% nested link retention, and degree-preserving rewiring; GCN and GATED (4 initializations), 3 seeds; 90 fits.
- **Result (thesis record, FOSCTTM GCN):** 0.039 / 0.033 / 0.035 / 0.049 / 0.086 / 0.435 (full → rewired). GATED is worse than GCN at 10% and on the rewired graph. See the `GATED_PBMC_GRAPH_EXPERIMENTS` report.

### 3.11 Inherited upstream suites (`experiments/common/upstream_suites/`)

The GLUE paper's own configured studies (multi-method benchmark, hyperparameter and HVG stability, prior corruption, cell subsampling, atlas, regulatory inference, triple-omics). Preserved as source; local completion is not established.

---

## 4. Overall picture (from the thesis record)

1. **The original GLUE graph encoder is a strong baseline.** Attention and static gating give metric-specific improvements but no robust general advantage over matched controls.
2. **The guidance graph's identity matters.** Severe link removal and degree-preserving rewiring disrupt alignment.
3. **Gate learning is noisy, initialization-dependent and weakly localized.**

The December 2026 experiments explain points 1 and 3 and sharpen point 2:
- free vertex tables absorb encoder-weight changes exactly when the propagation matrix stays invertible (`exp/redundancy-certificate`)
- message passing still shapes training and alone suffices to align modalities; a rewired graph fails (`exp/graph-ablation-2x2`)
- GLUE's regulatory score largely echoes the graph (`exp/heldout-edge-scoring`, `exp/heldout-paper-graph`)
- label-free pseudo-pairs give a consistent integration gain (`exp/pair-precision-sweep`)

---

## 5. Limitations

- **Results are external.** Run outputs, checkpoints and most metric tables are on Fir; the tree holds designs, code and a few compact metric files.
- **No GPU reproduction** of this integrated tree has been performed; frozen pipelines are tied to their original absolute paths.
- **Coverage gaps** listed by the branch itself: missing matched SHARE-seq GCN metrics; incomplete aggregate analysis for the 192-run stability study in the dated audits; unknown source revisions for some older checkpoints; no dedicated SHARE-seq graph-retention study located.
- **Few replicates** in the early studies (often one seed or three subsamples with one seed); transductive evaluation.
- **Thesis chapter mapping** is pending manuscript verification (`THESIS_EXPERIMENTS.md`).

---

## 6. How to inspect and plan runs

All of the following use only the Python standard library, contact no scheduler and train nothing:

```bash
python3 -B scripts/validate_release.py              # repository consistency
python3 -I -B experiments/common/test_launch.py     # planner tests
python3 -B experiments/launch.py --list             # all registered experiments
python3 -B experiments/launch.py pbmc_dimensions --dry-run --task 27
python3 -B experiments/launch.py share_dimensions --dry-run --task 35
```

To execute, copy `environments/workspace.integration.example.json` outside the checkout, replace every placeholder with verified architecture, environment, input and fresh output paths, and pass `--phase train|evaluate|all` explicitly. Keep one architecture per Python process. Existing outputs are never overwritten. Frozen pipelines (SHARE-seq gate stability, PBMC GATED graph perturbation, original-GCN graph controls) should not be relocated without a validated provenance adapter.

Start with `THESIS_EXPERIMENTS.md` (thesis-to-code map), then the relevant `experiments/<dataset>/<study>/README.md`, then `REPRODUCIBILITY.md`.
