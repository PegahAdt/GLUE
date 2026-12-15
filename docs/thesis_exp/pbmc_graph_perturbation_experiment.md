# How sensitive is GLUE to its guidance graph? Edge removal and rewiring on PBMC

**Branch:** `GATED_PBMC_GRAPH_EXPERIMENTS` (built on `GATED_GLUE`; commits `e72d767` and `c17254e`, 30 September 2026)
**Dataset:** 10x Multiome PBMC, full data (9,631 cells per modality)
**Author:** Pegah Aryadoost (MSc thesis, Simon Fraser University). Runs on the Alliance Fir cluster, autumn 2026.

This document explains the guidance-graph perturbation experiment: why it was run, how the perturbed graphs are built, what was found and how to repeat it. This branch contains the graph-perturbation code, its tests and the GATED-GLUE run configuration (18 runs). The matched original-GCN runs and the extra GATED initializations were run from separate worktrees; their code is preserved on `integration/thesis-release-candidate` (`evaluation/pbmc_graph_subsampling_gcn/`). Results come from the thesis research record (*Consolidated thesis research record*, 13 Dec 2026, sections "PBMC perturbation: ordinary GCN" and "Matched PBMC GCN versus GATED perturbations"), because the run outputs are on Fir, not in git.

---

## 1. Summary

- **Question.** How much does integration depend on the guidance graph? Does it survive losing most gene–peak links, and does it need the **right** links or only the right graph shape? And is GATED-GLUE, whose gates could in principle down-weight bad links, more robust than the original GLUE?
- **Design.** Six graphs: the original, four nested subsets keeping 75%, 50%, 25% or 10% of gene–peak relationships, and a degree-preserving rewired graph (only 0.16% of original pairs survive). Each graph trained with 3 model seeds; GATED at gate_init 0.95 on this branch, plus original GCN and GATED at 0.25 / 0.50 / 0.75 elsewhere (90 fits in total).
- **Answers.**
  1. **Moderate removal is harmless.** Keeping 50–75% of links leaves FOSCTTM unchanged or slightly better (GCN 0.033–0.035 vs 0.039 full).
  2. **Severe removal hurts, unevenly.** At 25%, FOSCTTM rises to 0.049 (GCN); at 10%, to 0.086, driven by one bad seed (0.038 / 0.183 / 0.038).
  3. **Rewiring breaks integration.** With degrees, weights and edge counts preserved but links scrambled, FOSCTTM is 0.43 (GCN) to 0.64 (GATED); MAP drops from 0.87 to 0.64.
  4. **GATED is not more robust.** It helps on many original-graph outcomes but is clearly worse than GCN at 10% retention (FOSCTTM 0.19–0.22 vs 0.086) and on the rewired graph.
- **Consequence.** GLUE needs the right gene–peak links, not just a sparse bipartite graph of the right shape. Learnable gates do not rescue a damaged graph.

---

## 2. Background and motivation

GLUE's only bridge between the RNA and ATAC feature spaces is the guidance graph. If the graph is wrong, the model can still match the two distributions, but it may overlay the wrong cell types. Two practical questions follow:

1. **Robustness:** real priors are incomplete. How many links can be lost before integration suffers?
2. **Specificity:** is it the specific gene–peak links that matter, or graph properties like degree and sparsity? A degree-preserving rewiring keeps every vertex's number of links but swaps which gene links to which peak, so it separates the two.

For GATED-GLUE there is a third question: learnable gates could down-weight bad links, so GATED might degrade more gracefully than GCN.

---

## 3. Experimental setup

### 3.1 Graphs (code: `evaluation/workflow/scripts/graph_perturbation.py`)

The original PBMC graph: 15,205 vertices (2,000 HVGs + 13,205 peaks), 13,493 gene–peak relationships (each as two directed edges), 15,205 self-loops, all weights 1 and signs +1.

| Condition | Construction | Gene–peak pairs kept |
|---|---|---|
| original | unchanged | 13,493 |
| retain_75 | first 75% of one seeded permutation of the sorted reciprocal pairs | 10,119 |
| retain_50 | first 50% (a subset of retain_75) | 6,746 |
| retain_25 | first 25% | 3,373 |
| retain_10 | first 10% | 1,349 |
| randomized | double-edge swaps on the bipartite gene–peak graph, 10 × 13,493 = 134,930 successful swaps | 22 of the originals survive (0.16%) |

All conditions keep **every vertex and every self-loop**. Subsets are **nested** (each smaller graph is contained in the larger ones), so differences between levels come from the links removed, not from a different random draw. The rewired graph preserves each vertex's degree, the reciprocal structure and the weight/sign multiset. Graph seed 0 for every condition.

### 3.2 Model and training

GATED-GLUE (`--graph-encoder gated`, gate_init 0.95, λ_keep 0), latent 50, PCA/LSI 100, 2 × 256 hidden, dropout 0.2, `lam_graph=0.02`, `lam_align=0.05`, `lr=0.002`, 10 negative samples, batch 128, `--require-converge`. Model seeds 0, 1, 2. One H100, 8 CPUs, 16 GB per task (memory sized from measured peaks of earlier GATED runs, `resource_usage.csv`).

### 3.3 The wider matched study

| Encoder | Settings | Fits |
|---|---|---|
| GATED (this branch) | gate_init 0.95 | 6 graphs × 3 seeds = 18 |
| GATED (other worktrees) | gate_init 0.25, 0.50, 0.75 | 54 |
| Original GCN (`pbmc_graph_subsampling_gcn`) | unchanged GLUE | 18 |

Same graphs (verified edge for edge against the GATED checkpoints), same cells, same settings.

### 3.4 Evaluation

The thesis's PBMC integration metrics on all cells (MAP, NMI, ASW, graph connectivity, neighbour conservation, batch ASW, SAS, FOSCTTM).

---

## 4. Procedure

1. Write and test the perturbation utilities (`graph_perturbation.py`, `evaluation/tests/test_graph_perturbation.py`: nesting, degree preservation, self-loops, reciprocal structure, swap accounting).
2. Extend the runner to build the perturbed graph from CLI options and record its metadata in `run_info.yaml` (`--graph-perturbation {none,subsample,randomize}`, `--graph-retain-fraction`, `--graph-swap-multiplier`, `--graph-seed`).
3. Validate the 18-row manifest; dry-run every command (`DRY_RUN=1`).
4. Train the 18 GATED runs as a Slurm array (`0-17%3`); each writes embeddings, the model and `gate_diagnostics.yaml`.
5. Run the matched GCN and other-initialization fits; evaluate all 90.

---

## 5. Results

### 5.1 FOSCTTM by graph (means over 3 seeds; lower is better)

| Graph | GCN | GATED 0.25 | GATED 0.50 | GATED 0.75 | **GATED 0.95 (this branch)** |
|---|---|---|---|---|---|
| Full | 0.0388 | 0.0402 | 0.0363 | 0.0332 | **0.0349** |
| 75% | 0.0334 | 0.0375 | 0.0368 | 0.0365 | **0.0326** |
| 50% | 0.0354 | 0.0437 | 0.0389 | 0.0349 | **0.0376** |
| 25% | 0.0491 | 0.1317 | 0.0543 | 0.0661 | **0.0521** |
| 10% | 0.0860 | 0.1963 | 0.1854 | 0.2161 | **0.1871** |
| Rewired | 0.4349 | 0.6388 | 0.6214 | 0.5930 | **0.4521** |

### 5.2 Original GCN, all metrics

| Metric | 100% | 75% | 50% | 25% | 10% | Rewired |
|---|---|---|---|---|---|---|
| MAP ↑ | 0.869 | 0.875 | 0.872 | 0.866 | 0.824 | 0.636 |
| NMI ↑ | 0.830 | 0.829 | 0.832 | 0.827 | 0.794 | 0.591 |
| Cell ASW ↑ | 0.605 | 0.613 | 0.616 | 0.617 | 0.599 | 0.523 |
| Graph conn. ↑ | 0.963 | 0.972 | 0.963 | 0.971 | 0.970 | 0.754 |
| Neighbour cons. ↑ | 0.305 | 0.310 | 0.305 | 0.304 | 0.300 | 0.284 |
| Batch ASW ↑ | 0.865 | 0.895 | 0.877 | 0.879 | 0.831 | 0.578 |
| SAS ↑ | 0.908 | 0.914 | 0.918 | 0.918 | 0.924 | 0.883 |
| FOSCTTM ↓ | 0.039 | 0.033 | 0.035 | 0.049 | 0.086 | 0.435 |

Per seed, GCN FOSCTTM at 10% is 0.038 / 0.183 / 0.038, and on the rewired graph 0.569 / 0.629 / 0.106. Single seeds can fail or survive, so means hide bimodal behaviour.

### 5.3 MAP, GCN vs GATED

- **Full graph:** GCN 0.869; best GATED 0.878.
- **10%:** GCN 0.824; GATED 0.740 / 0.776 / 0.745 / 0.734 (gate_init 0.25 / 0.50 / 0.75 / 0.95).
- **Rewired:** GCN 0.636; GATED 0.563 / 0.526 / 0.542 / 0.632.

### 5.4 Which architecture wins, by graph

Counts of 36 directional metric outcomes × 4 GATED initializations (not independent tests):

| Graph | GATED mean wins | GCN mean wins | GATED wins in all seeds | GCN wins in all seeds |
|---|---|---|---|---|
| Original | 116 | 27 | 62 | 2 |
| 75% | 49 | 95 | 15 | 42 |
| 50% | 63 | 81 | 15 | 34 |
| 25% | 41 | 103 | 6 | 23 |
| 10% | 3 | 141 | 0 | 107 |
| Rewired | 8 | 136 | 0 | 94 |

GATED's advantage on the intact graph turns into a clear disadvantage as the graph is damaged.

---

## 6. What this means for the thesis

1. **The graph's content is essential.** Rewiring that keeps every structural statistic but scrambles the links collapses integration, as the December 2026 ablation also found on SHARE-seq (`exp/graph-ablation-2x2`, conditions C5/C6). A sparse bipartite coupling is not enough; the specific gene–peak links carry the cross-modal correspondence.
2. **The graph is redundant up to a point.** Half the links can go without loss; below about a quarter, integration becomes unstable and seed-dependent.
3. **Learnable gates do not provide robustness.** If gates could identify bad links, GATED should beat GCN on damaged graphs; instead it degrades faster. This fits the later finding that gate values are not identifiable from the data (`exp/redundancy-certificate`).
4. **Report seeds, not only means.** The 10% and rewired conditions are bimodal.

---

## 7. Limitations

- **One graph seed.** Each perturbation level is a single draw, so these results show sensitivity to these particular graphs, not to all perturbations of that size.
- **3 model seeds,** and some conditions are bimodal.
- **One dataset** (PBMC); a SHARE-seq edge-retention study was not located.
- **Transductive evaluation** on all cells.
- **Results are not in git.** The complete per-run CSV for the 36-outcome comparison was not available to the thesis record; values above are from its tables.
- **GLUE v0.2.0** base.

---

## 8. Reproducibility

### 8.1 Files on this branch

| What | Where |
|---|---|
| Perturbation utilities | `evaluation/workflow/scripts/graph_perturbation.py` (`subsample_reciprocal_pairs`, `randomize_topology`) |
| Runner integration | `evaluation/workflow/scripts/run_GLUE.py` |
| Tests | `evaluation/tests/test_graph_perturbation.py` |
| Run configuration (18 runs) | `evaluation/pbmc_graph_perturbation/manifest.csv` |
| Launcher | `evaluation/pbmc_graph_perturbation/run_array.sbatch` |
| Design notes, inputs, resources | `evaluation/pbmc_graph_perturbation/README.md`, `resource_usage.csv` |

### 8.2 Inspect without training

```bash
cat evaluation/pbmc_graph_perturbation/manifest.csv
bash -n evaluation/pbmc_graph_perturbation/run_array.sbatch
DRY_RUN=1 bash evaluation/pbmc_graph_perturbation/run_array.sbatch        # all 18 commands
DRY_RUN=1 bash evaluation/pbmc_graph_perturbation/run_array.sbatch 15     # one task
pytest evaluation/tests/test_graph_perturbation.py
```

### 8.3 Run

The launcher reads the inputs from `/project/6001426/paa40/GlUE_Exp/GLUE/evaluation/results_gcn_h100/raw/10x-Multiome-Pbmc10k/original/` (`rna.h5ad`, `atac.h5ad`, `…/sub.graphml.gz`) and the GLUE environment at `/project/6001426/paa40/GlUE_Exp/GLUE/conda`; adjust both first. Then:

```bash
sbatch --array=0-17%3 evaluation/pbmc_graph_perturbation/run_array.sbatch
```

Results are written to `evaluation/pbmc_graph_perturbation/results/10x-Multiome-Pbmc10k/<condition>/graph_seed:0/model_seed:<s>/`; existing run directories are refused, never overwritten.

### 8.4 Checking a reproduction

- The rewired graph's `run_info.yaml` should report 134,930 accepted swaps and 22 surviving original pairs.
- Original-graph FOSCTTM should be near 0.035; rewired near 0.45 or worse.
