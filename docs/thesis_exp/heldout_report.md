# Agent 5: held-out edge scoring with external validation (`exp/heldout-edge-scoring`)

Status: **IN PROGRESS** (sections marked *pending* are filled when the training array and post-processing finish).

## Decisions log

| Date | Item | Options found | Choice | Reason | Evidence |
|---|---|---|---|---|---|
| 2026-12-14 | Dataset | PBMC primary per brief | PBMC 10x Multiome | External truth exists for human | brief |
| 2026-12-14 | PBMC guidance graph | `GLUE/data/dataset/10x-Multiome-Pbmc10k-guidance.graphml.gz`; `GLUE_GATED_PBMC/.../graphs/original.graphml.gz`; thesis reference `GLUE/evaluation/results_gcn_h100/raw/10x-Multiome-Pbmc10k/original/gene_region:combined-extend_range:0-corrupt_rate:0.0-corrupt_seed:0/sub.graphml.gz` | the thesis reference `sub.graphml.gz` | Referenced by thesis config `experiments/pbmc/gcn_comparison` (branch `integration/thesis-release-candidate`); matches thesis numbers exactly: 15,205 vertices, 13,493 unique pairs, 26,986 directed non-self edges, 15,205 self-loops | `results/step0_summary.json` (sha256 `7c426bca…`) |
| 2026-12-14 | PBMC cells | `GLUE/data/dataset/10x-Multiome-Pbmc10k-{RNA,ATAC}.h5ad` (symlinked by the thesis reference run) | these | 9,631 cells per modality, 2,000 HVGs | `configs/inputs.json` |
| 2026-12-14 | Cell-type label | `cell_type` (19 levels), `sub.cluster`, `seurat_clusters` | `cell_type` | Used by thesis/upstream evaluation scripts | `evaluation/workflow/scripts/cell_integration.py` |
| 2026-12-14 | PBMC split | no PBMC split file in thesis material | addendum recipe: sorted IDs, `default_rng(0).permutation`, 81/9/10 % | Required by addendum | `split_pbmc.csv`: 7,801 / 866 / 964, sha256 `2751383c19ba9193983c11f7c1e407614af7df5232de303b31aea60467516bd9` |
| 2026-12-14 | SHARE-seq split | given by Pegah (Experiment J, seed 8036221) | copied to `split_shareseq_thesis_expJ.csv.gz` | Partition counts verified: 26,107 / 2,901 / 3,223 | sha256 `dd35071600609a02c40306b93315e920ae13acad35f056b564f68da06e5dc24b` |
| 2026-12-14 | Step 5 (SHARE-seq, optional) | run / skip | **not run** (pending budget after PBMC) | Optional; would need another fold grid; PBMC prioritized | — |
| 2026-12-14 | External truth files | none on disk | downloaded to `outputs/downloads` | Needed for step 3; addendum replaces "ask before downloading" | MD5s in `outputs/fetch.log` |
| 2026-12-14 | pcHi-C source | Cell supplement `mmc4.zip` (HTTP 403 for scripts); authors' OSF deposit `osf.io/u8tzp` | OSF `PCHiC_peak_matrix_cutoff5.txt.gz` (MD5 `447698a6…`) + design `human_PCHiC_hg19_HindIII_design.tar.gz` (MD5 `51d9a072…`, identical to upstream README) | Same matrix (README: only cluster-ID numbering differs from DATA_S1, not used) | `prepare_truth.sh` |
| 2026-12-14 | GTEx v8 source | old bucket `gtex_analysis_v8` (403); new `adult-gtex/bulk-qtl/v8/single-tissue-cis-qtl` | new bucket | MD5 `d35b3215…` identical to upstream README | `outputs/fetch.log` |
| 2026-12-14 | Liftover | hg19→hg38 for HindIII fragments/baits (upstream) | UCSC `hg19ToHg38.over.chain.gz`, `kent_tools/486` liftOver | As upstream; 2,990 / 835,666 fragments and 40 / 22,056 baits unmapped | `outputs/truth/hic/Human_hg38/*.unmapped` |
| 2026-12-14 | Python env | conda (forbidden); wheelhouse venv | venv from Alliance wheelhouse; `leidenalg` needs module `igraph/0.10.16`; `muon` omitted (unused) | Policy; `estimate_balancing_weight` uses Leiden | `requirements.txt` |
| 2026-12-14 | Location | addendum: clone in `/project` | **scratch** (`/scratch/paa40/glue_thesis_exp/heldout/{repo,venv,outputs}`), venv per job in `$SLURM_TMPDIR` | `/project` def-chauvec hit its file quota (4,997K/5,000K) during setup; Pegah's storage update | `diskusage_report` |
| 2026-12-14 | `/project` clone cleanup | delete my clone `/project/6001426/paa40/GlUE_Exp/heldout` (460 files, created 11:15, verified fully copied) | **not deleted**: blocked by Claude Code's safety check (it was the session working directory) | Needs Pegah to run `rm -rf /project/6001426/paa40/GlUE_Exp/heldout` | — |
| 2026-12-14 | Cell preprocessing | upstream PCA/LSI on all cells | PCA/LSI fitted on training cells; validation cells projected (fold-in) | Validation cells must not influence training; tested equal to upstream when fit on all cells | `preprocess.py`, `tests/.../test_preprocess.py` |
| 2026-12-14 | Feature embedding for scores | `encode_graph` with full vs training graph | with the graph the model was trained on | `encode_graph` computes `A·R`; using the full graph would leak the held-out edge into `S_heldout` | `train.py` |
| 2026-12-14 | Folds | — | K=5; per gene, relationships sorted by TSS distance and dealt round-robin from a balanced seeded offset | Each gene spread across min(n,5) folds (1,791/1,791 genes), bins balanced; ~2,600 peaks become isolated (self-loop only) in each fold model since 96% of peaks link to one gene | `folds.py`, `step0_summary.json` |
| 2026-12-14 | `metacell_corr` | upstream: k-means on PCA, 200 metacells, raw summed counts | k-means on seed-0 full model RNA latent (training cells), target 30 cells/metacell (≈260), counts CPM-normalized; undefined correlations set to 0 | Brief; CPM removes library-size confounding | `scores.py` |
| 2026-12-14 | Step 4 feasibility | strict pool (modelled peaks): only 10.1% of relationships have a decoy, 0% in [0,2 kb) | **variant**: decoy pool = all ATAC peaks, same chromosome, TSS distance ±25%, not linked; 25% (3,373) replaced | Strict design infeasible for 25%; variant feasible for 61.7% (0.06% in [0,2 kb), so that bin is not evaluable) | `results/step4_corrupt_summary.json` |
| 2026-12-14 | Step 4 confound | 3,026 / 3,373 decoy peaks were not modelled before (become new vertices) | also report subset with previously-modelled decoy peaks only (347) | "peak is new" could separate classes independently of co-activity | `step4_evaluate.py` |
| 2026-12-14 | Compute | MIG 1g.10gb (Pegah's recent successful jobs, `--account=def-chauvec`, `--gres=gpu:nvidia_h100_80gb_hbm3_1g.10gb:1`) | 24 fits (18 main + 6 step 4), `%8`, 1 h 40 min cap | Estimate ≈16 MIG-h (cap 40), counted conservatively as GPU-h; within 40 GPU-h budget, so launched without waiting (addendum) | `sacct` job 10674664 |

## Design

*pending*

## Results

*pending*
