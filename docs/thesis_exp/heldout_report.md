# Agent 5: held-out edge scoring with external validation (`exp/heldout-edge-scoring`)

Status: **complete for PBMC (steps 0–4)**; step 5 (SHARE-seq, optional) not run. Branch `exp/heldout-edge-scoring`, local commits only (no push credentials in the agent environment; Pegah pushes).

## Decisions log

| Date | Item | Options found | Choice | Reason | Evidence |
|---|---|---|---|---|---|
| 2026-12-14 | **Handoff: state reconstructed** (new session) | — | continue from commit `7f7fc44` (clean tree) | `7f7fc44` (canonical check) is one commit after `f943327`. `config_check.json` exists and says `compliant: true` for the 24 finished runs. No heldout jobs running or pending; jobs after `f943327`: 10697544 (failed, 1 s), 10697623, 10697777, 10698226, all CPU-only canonical checks. Differences from the handoff brief: the branch is already on GitHub at `f943327`, and the old `/project` clone no longer exists | `git log`, `squeue`, `sacct`, `git ls-remote` |
| 2026-12-14 | Step 4 decoy weights | task: every decoy must have weight 1 | keep the existing corrupted graph (sha256 `837a4b69…`) | `step4_build_corrupt.py` already gives every inserted edge weight 1 and sign +1, so edge weights cannot explain the earlier in-sample advantage | `step4_build_corrupt.py` (`attrs`) |
| 2026-12-14 | Step 4 seeds | seed 0 only so far | add model seeds 1 and 2 (12 fits: 5 folds + full, 2 seeds), same decoy draw | Task asks for 3 seeds; two fits bundled per array task (fits take < 15 min). Estimate ≈ 2.6 GPU-h | `configs/corrupt_seeds12.txt` |
| 2026-12-14 | Step 4 rerun completed | — | 3-seed results replace the seed-0 table (seed 0 stays in the per-seed table) | All fits finished first time; **2.65 GPU-h** including smoke, **8.2 GPU-h** for the experiment so far. Recomputed step 3 tables are byte-identical to the committed ones | jobs 10755247 (smoke), 10755248 (grid), 10755249 (post); `outputs/analysis/main_decoy3seeds` |
| 2026-12-14 | Step 4 degree check (post hoc) | — | added `step4_degree.py` | The 347-decoy subset had an untested confound: those peaks usually keep their own original link, so they have more links than most original peaks | `results/step4_degree_*.csv`, job 10769451 |
| 2026-12-14 | Compliance after the rerun | — | `config_check.py` rerun over all 36 runs: `compliant: true` | Now also fails on any epoch or cell cap and on any non-1 weight in the corrupted graph. Nothing was non-canonical, so the 24 earlier runs were not repeated | `config_check.json`, job 10769451 |
| 2026-12-14 | RNA counts used for training | scaled `X` of the glue-ready file; raw counts | raw counts; PBMC results stay canonical, no rerun | counts verified: cell-by-cell equality with the glue-ready `layers['counts']` (agent) + integer and per-cell-total check (run by Pegah): shape (9631, 29095), float32, min stored value 1.0, all whole numbers, per-cell totals min / median / max 1006 / 3712 / 22586 | `counts_verification.json`, `config_check.json` |
| 2026-12-14 | Dataset | PBMC primary per brief | PBMC 10x Multiome | External truth exists for human | brief |
| 2026-12-14 | PBMC guidance graph | `GLUE/data/dataset/10x-Multiome-Pbmc10k-guidance.graphml.gz`; `GLUE_GATED_PBMC/.../graphs/original.graphml.gz`; thesis reference `GLUE/evaluation/results_gcn_h100/raw/10x-Multiome-Pbmc10k/original/gene_region:combined-extend_range:0-corrupt_rate:0.0-corrupt_seed:0/sub.graphml.gz` | the thesis reference `sub.graphml.gz` | Referenced by thesis config `experiments/pbmc/gcn_comparison` (branch `integration/thesis-release-candidate`); matches thesis numbers exactly: 15,205 vertices, 13,493 unique pairs, 26,986 directed non-self edges, 15,205 self-loops | `results/step0_summary.json` (sha256 `7c426bca…`) |
| 2026-12-14 | PBMC cells | `GLUE/data/dataset/10x-Multiome-Pbmc10k-{RNA,ATAC}.h5ad` (symlinked by the thesis reference run) | these | 9,631 cells per modality, 2,000 HVGs | `configs/inputs.json` |
| 2026-12-14 | Cell-type label | `cell_type` (19 levels), `sub.cluster`, `seurat_clusters` | `cell_type` | Used by thesis/upstream evaluation scripts | `evaluation/workflow/scripts/cell_integration.py` |
| 2026-12-14 | PBMC split | no PBMC split file in thesis material | addendum recipe: sorted IDs, `default_rng(0).permutation`, 81/9/10 % | Required by addendum | `split_pbmc.csv`: 7,801 / 866 / 964, sha256 `2751383c19ba9193983c11f7c1e407614af7df5232de303b31aea60467516bd9` |
| 2026-12-14 | SHARE-seq split | given by Pegah (Experiment J, seed 8036221) | copied to `split_shareseq_thesis_expJ.csv.gz` | Partition counts verified: 26,107 / 2,901 / 3,223 | sha256 `dd35071600609a02c40306b93315e920ae13acad35f056b564f68da06e5dc24b` |
| 2026-12-14 | Step 5 (SHARE-seq, optional) | run / skip | **not run** | Optional; Pegah asked to stop once everything is committed. Thesis split already copied for a later run | — |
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
| 2026-12-14 | Compute | MIG 1g.10gb (Pegah's recent successful jobs, `--account=def-chauvec`, `--gres=gpu:nvidia_h100_80gb_hbm3_1g.10gb:1`) | 24 fits (18 main + 6 step 4), `%8`, 1 h 40 min cap | Estimate ≈16 MIG-h, within 40 GPU-h budget, so launched without waiting (addendum). **Actual: 5.55 MIG-slice hours in total, smoke tests included** (counted as GPU-h); 0.08 CPU-job hours. No failed grid tasks | `sacct` jobs 10674664 (grid), 10674669 (post) |
| 2026-12-14 | Step 4 STOP | — | logged, continued (addendum §5) | Within budget | this table |
| 2026-12-14 | Git push | — | not pushed | No credentials in the agent environment; Pegah pushes herself | — |
| 2026-12-14 | Seed-0 fold early stopping | identical stopping epochs across the 5 seed-0 fold models (pretrain 62/43, fine-tune 98/79) | kept | Verified from each `train.log`; metrics differ between folds, so the models differ; early stopping is dominated by the data terms (λ_graph = 0.02) | `results/integration_per_run.csv` |
| 2026-12-14 | Canonical-configuration audit (spec received after the runs) | canonical graph `GLUE/GLUE/data/dataset/10x-Multiome-Pbmc10k-guidance.graphml.gz` (sha256 `aae173e4…`) as stored is the **full** prior graph (136,289 vertices, 94,313 pairs), not the spec's 15,205 / 13,493 | treat the canonical graph restricted to model features (2,000 HVGs + 13,205 HVF peaks of the canonical ATAC file) as the training graph | That restriction gives exactly 15,205 / 13,493 / 26,986 / 15,205 and is **edge-for-edge identical** to the graph trained on (`sub.graphml.gz`, sha256 `7c426bca…`). Upstream's benchmark passes this same sub-graph to `run_GLUE.py` (`evaluation/workflow/rules/methods.smk:204`) | `config_check.json` |
| 2026-12-14 | Canonical cells | canonical `*-glue-ready.h5ad` vs loaded `GlUE_Exp/GLUE/data/dataset/*.h5ad` | keep finished runs; mark them canonical | Canonical RNA `layers["counts"]` and ATAC `X` are identical to the loaded matrices (checked over all entries). Cell and feature order, HVGs, HVF peaks and `cell_type` are identical too. The canonical precomputed `X_pca`/`X_lsi` (fitted on all cells) are deliberately not used | `config_check.json` |
| 2026-12-14 | `fit(edge_weight=, edge_sign=)` | spec asks for these keywords | omitted | scglue 0.4.1 (= master) has no such keywords (`TypeError` in the first smoke run); it reads the `weight`/`sign` attributes by name (`scglue/models/data.py:766`), which is the same behaviour | `config_check.json` |
| 2026-12-14 | Reruns | — | **none needed** | All 24 finished runs use the canonical configuration: same hyperparameters (`lam_align` 0.05), both stages and balancing ran, and preprocessing was fitted on training cells only. `compliant: true` | `config_check.json` |

## Canonical GLUE configuration: compliance

`thesis_exp/heldout/config_check.json` (written by `config_check.py`) reports **`"compliant": true`**. It contains:
* the SHA-256 of every graph, `.h5ad` and split file loaded;
* measured graph structure (weights all 1, signs all +1);
* proof that the trained graph equals the canonical graph restricted to model features, and that the loaded counts equal the canonical glue-ready counts;
* the resolved model, compile and fit arguments of `pbmc_full_seed0` (`lam_align` = 0.05, RMSprop, lr 2e-3), with evidence that pretrain, balancing and fine-tune all ran;
* a check that all 36 runs share identical hyperparameters and stage outputs, with no epoch or cell cap;
* the corrupted graph's structure (all weights 1).

Intentional deviations, all required by the task: fold-removed graphs; the step 4 corrupted graph, whose decoy peaks become new vertices; and encoding feature embeddings with each model's own training graph. Every derived graph comes from the canonical HVF-restricted graph (canonical file sha256 `aae173e4fed75e92886dbc4f83d1bc16ec349adad97b189f254c7c903711701d`; corrupted graph sha256 `837a4b69…`).

**Interpretation note.** In this graph a gene links only to peaks overlapping its gene body or 2 kb promoter. "Distal" relationships (the 10–150 kb and ≥ 150 kb bins) are therefore peaks **inside long gene bodies, mostly introns**, not extragenic enhancers. All pcHi-C and eQTL results above are for intragenic relationships.

## Design

* **Data.** 10x Multiome PBMC, thesis reference inputs (see log). Training uses the 7,801 training cells only, unpaired: each modality gets distinct `obs_names` (`_RNA` / `_ATAC`), ATAC rows are shuffled, no labels are used and `use_obs_names` is off. Evaluation uses the 866 validation cells (true pairing and `cell_type` only there). The 964 test cells were never loaded into a model or evaluated.
* **Model.** GCN-GLUE (scglue 0.4.1 = master), thesis PBMC hyperparameters (= upstream defaults: latent 50, h_depth 2, h_dim 256, dropout 0.2, λ_graph 0.02, λ_align 0.05, lr 2e-3, neg_samples 10, val_split 0.1, batch 128, PCA/LSI 100). Two stages as upstream `run_GLUE.py`: pretrain, Leiden balancing weights, fine-tune. No changes inside `scglue/`.
* **Graph.** `rna_anchored_prior_graph(gene_region="combined", extend_range=0, propagate_highly_variable=True)`, restricted to 2,000 HVGs and the 13,205 peaks linked to them. All weights are 1 and all signs +1 (no distance weighting). TSS distances: median 66 kb, 28% of pairs ≥ 150 kb (long gene bodies). Genes have a median of 4 relationships (max 85), and 209 HVGs have none. 96% of peaks link to exactly one gene.
* **Folds (step 1).** K = 5 relationship folds, stratified by gene and distance (`folds.py`). The fold-f model is trained on the graph without fold f (both directions removed; all vertices and self-loops kept). There are 18 fits: 5 folds × 3 seeds plus 3 full-graph models.
* **Scores (step 2).** `S_heldout` is the cosine of feature-embedding means, computed with **the graph the fold model was trained on** (otherwise `A·R` would leak the held-out edge) and averaged over seeds. `S_insample` is the same cosine from the full model (the official scglue score). `distance` = −|TSS distance|. `metacell_corr` is a **paired baseline**: 260 metacells (k-means on the seed-0 full model's RNA latent of training cells), CPM, Spearman. `random` is uniform with seed 0.
* **Labels (step 3).** Ported line by line from upstream `experiments/RegInf/s01_preprocessing.py` (`labels.py`):
  * **pcHi-C positive:** gene promoter within 1 kb of a bait, and a bait–other-end link with CHiCAGO > 5 in any of Mon, nCD4, tCD4, aCD4, naCD4, nCD8, tCD8, nB, tB (plus same-fragment links), and the other end within 1 kb of the peak. hg19 fragments were lifted to hg38.
  * **eQTL positive:** a GTEx v8 whole-blood significant variant for the gene overlaps the peak.
  * **Negatives:** all other graph relationships of eligible genes (gene has a bait / is in the eGenes table).
  * **Universe:** graph relationships only, since a held-out score exists only for those. Upstream instead scores all pairs within 150 kb of the TSS.
  * **pcHi-C distance cut:** pairs < 10 kb are excluded (fragment resolution), so the pcHi-C bins start at 10 kb.
* **Metrics.** Overall and within-bin AUROC/AUPRC, plus within-gene AUROC averaged over genes with ≥ 1 positive and ≥ 1 negative. 95% CIs come from 1,000 bootstrap resamples over genes, including for paired differences. No p-values.
* **Step 4.** 25% of relationships (3,373) were replaced by distance-matched decoys drawn from the expanded pool (see log), then a 5-fold + full scheme was trained with seeds 0–2 (one decoy draw). Decoy edges have weight 1 and sign +1, like every original edge. Positive = original relationship. The [0, 2 kb) bin has no decoys, so it can't be evaluated.

## Key results

Figures: `docs/thesis_exp/heldout_figures/step3_{eqtl,pchic}_auroc.png`, `step4_{all,decoy_peak_previously_modelled}_auroc.png` (full-size copies in `outputs/analysis/main/figures`).

1. **Sanity check: holding out 20% of relationships does not hurt integration.** On the canonical graph, fold minus full is within ±0.02 on all 8 metrics for every seed. On the corrupted graph the per-seed differences are larger and go both ways (up to −0.042 SAS, +0.031 ASW omics), with each seed compared to a single full model.
2. **The in-sample score is saturated by each edge's own pull.** Linked pairs have mean cosine ≈ 0.75 in the full model, against ≈ 0.30 held out. Spearman correlation with the paired metacell correlation is 0.30 for in-sample and 0.45 for held-out.
3. **eQTL.** `S_heldout` beats `S_insample` in every seed: overall +0.097 [+0.076, +0.119], within gene +0.233 [+0.199, +0.266], and within the [2, 10 kb), [10, 50 kb) and [50, 150 kb) bins by +0.10 to +0.14 (CIs exclude 0). `S_insample` is at or below chance (overall 0.483; within gene 0.401). `S_heldout` is above chance within the [2, 10 kb), [10, 50 kb) and [50, 150 kb) bins (0.55–0.58; CIs exclude 0.5; in [0, 2 kb) and ≥ 150 kb the CIs touch 0.5), beats distance in [2, 10 kb) and [10, 50 kb) (+0.06, +0.05; CIs exclude 0), and ties distance elsewhere. It is still at or below the paired metacell baseline.
4. **pcHi-C (≥ 10 kb).** Every score is weak (AUROC 0.46–0.62). `S_insample` is slightly ahead of `S_heldout` overall (−0.027 [−0.059, +0.004] for held-out minus in-sample). `S_heldout` is slightly ahead within gene (+0.040 [−0.005, +0.083]). Distance is *anti*-informative here: farther pairs are more often pcHi-C-positive within a gene (within-gene AUROC 0.327), except in the ≥ 150 kb bin.
5. **Step 4 (3 seeds, every decoy weight 1).**
   * **All decoys:** both scores separate original from inserted relationships about equally within distance bins ([2,10) +0.026 [-0.045, +0.092], [10,50) +0.002 [-0.029, +0.033], [50,150) +0.014 [-0.013, +0.040], ≥150 kb +0.012 [-0.016, +0.039]; held-out minus in-sample). Held-out is slightly better overall (+0.023 [+0.009, +0.038]) and within gene (+0.050 [+0.029, +0.069]).
   * **347 decoys whose peak was already modelled:** in-sample separates better in all 3 seeds (overall -0.126 [-0.156, -0.099]; [10,50) -0.188 [-0.253, -0.125]; [50,150) -0.163 [-0.221, -0.105]; ≥150 kb -0.117 [-0.162, -0.074]). **Edge weights cannot be the cause: every edge, decoys included, has weight 1.**
   * **Peak degree explains most of it (post hoc check).** 282 of these 347 decoy peaks have 2 or more gene links, against 6% of originals. Among peaks with 2 or more links the gap is -0.024 [-0.055, +0.008] overall, -0.050 [-0.120, +0.020] in [50,150) and +0.002 [-0.060, +0.057] at ≥150 kb. An in-sample advantage remains in [10,50) (-0.068 [-0.139, -0.003], 46 decoys); [2,10) has only 5 decoys.
   * **Degree-1 peaks, all decoys (2,993):** held-out is better overall (+0.036 [+0.019, +0.051]) and within gene (+0.070 [+0.047, +0.092]); within bins the differences are +0.01 to +0.03 and their CIs include 0.

## Verdicts on the pre-registered predictions

| Prediction | Verdict | Evidence |
|---|---|---|
| P1: `S_insample`'s advantage over `distance` shrinks a lot within distance bins | **Not supported** | eQTL: `S_insample` has no advantage to shrink; it is below distance overall (−0.187 [−0.215, −0.158]) and below it in every bin by point estimate (CIs exclude 0 in [10, 50 kb) and [50, 150 kb)). pcHi-C: the advantage does not shrink (+0.075 overall vs +0.085 in [10, 50 kb) and [50, 150 kb)) and reverses in ≥ 150 kb (−0.054). Distance is itself below chance for pcHi-C within this universe, so the pcHi-C comparison is fragile |
| P2: `S_heldout` keeps signal beyond distance within bins | **Supported for eQTL (modest); inconclusive for pcHi-C** | eQTL: above chance in three of five bins (CIs touch 0.5 in [0, 2 kb) and ≥ 150 kb), and above distance in [2, 10 kb) and [10, 50 kb) with CIs excluding 0. pcHi-C: within-bin AUROC 0.51–0.54, CIs touch 0.5 except [50, 150 kb) |
| P3: in step 4, `S_heldout` separates inserted from original better than `S_insample` | **Not supported within distance bins** | 3 seeds: no within-bin difference whose CI excludes 0 on all decoys; a small held-out advantage only overall and within gene. The reversed result on the 347-decoy subset mostly reflects peak degree |

**Interpretation, consistent with the reparameterization hypothesis.** The graph shapes feature embeddings mainly through each edge's own likelihood term. As a result the in-sample cosine mostly says "this pair is in the prior", and it carries little or even negative eQTL information beyond that. A model that never saw the edge places the peak through the data alone (most held-out peaks have only their self-loop), and that recovers real eQTL co-activity signal beyond distance. It does not exceed a simple paired metacell correlation, however. The step 4 decoy test does not discriminate the two scores within distance bins (3 seeds), so the "inflation" claim is supported by the external-truth comparison, not by the corruption test.

## Deviations from the brief

* **External universe:** prior-graph relationships (gene body + promoter), not upstream's 150 kb TSS window, because held-out scores exist only for graph edges. Positive rates per bin are reported.
* **Unimodal reference for neighbor conservation:** train-fitted, projected PCA/LSI (upstream used precomputed unirep files).
* **`metacell_corr`:** CPM-normalized, ≈ 260 metacells from the RNA latent (upstream: raw sums, 200 metacells from PCA).
* **Step 4:** expanded decoy pool (the strict pool was infeasible); one decoy draw shared by the 3 model seeds; a previously-modelled-decoy subset and a post hoc degree-matched comparison were added.
* **Data sources:** pcHi-C matrix from the authors' OSF deposit (identical design-file MD5); GTEx from the new bucket (identical MD5).
* **Storage:** work done on `/scratch` (the `/project` group file quota was full). The old `/project` clone no longer exists (checked at handoff).
* **Steps not run:** step 5 and the optional `regulatory_inference` p-values.

## Open issues

* The step 4 previously-modelled-decoy subset is small (347 decoys, only 7 in [2, 10 kb)). It removes the "peak is new" confound but introduces a peak-degree one. The 3 seeds share one decoy draw, so variation between draws is not measured.
* pcHi-C labels on gene-body relationships are dominated by long-range pairs; distance being anti-informative suggests label/universe interactions worth checking before thesis use.
* All results come from a single dataset (PBMC). A SHARE-seq internal check (step 5) remains possible with the committed thesis split.

## Reproduce

`thesis_exp/heldout/`: `prepare_truth.sh` → `step0_characterize.py` → `make_split.py` → `step4_build_corrupt.py` → `make_configs.py {main,corrupt}` → `sbatch --array=0-23%8 run_one.sh configs/grid.txt` → `PER_TASK=2 sbatch --array=0-5 run_one.sh configs/corrupt_seeds12.txt` → `sbatch run_post.sh RUNS main "0 1 2" 1000 both` → `step4_degree.py` → `config_check.py` → `summarize.py`. Each run writes `receipt.json`, `resolved_config.json` (+ SHA-256), `pip_freeze.txt` and `module_list.txt` under `/scratch/paa40/glue_thesis_exp/heldout/outputs/runs/<run>/`.

## Tables

### Per-run validation integration metrics

| run | min | pre ep | pre ES | ft ep | ft ES | MAP | NMI | ASW ct | GC | SAS | ASW omics | NC | FOSCTTM↓ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pbmcC_fold0_seed0 | 11.992 | 62 | 43 | 98 | 79 | 0.885 | 0.794 | 0.616 | 0.971 | 0.256 | 0.792 | 0.361 | 0.039 |
| pbmcC_fold1_seed0 | 12.404 | 62 | 43 | 98 | 79 | 0.887 | 0.786 | 0.610 | 0.986 | 0.277 | 0.798 | 0.367 | 0.038 |
| pbmcC_fold2_seed0 | 11.971 | 62 | 43 | 98 | 79 | 0.880 | 0.781 | 0.602 | 0.951 | 0.255 | 0.752 | 0.362 | 0.045 |
| pbmcC_fold3_seed0 | 12.496 | 62 | 43 | 98 | 79 | 0.881 | 0.778 | 0.604 | 0.959 | 0.215 | 0.743 | 0.368 | 0.045 |
| pbmcC_fold4_seed0 | 13.244 | 62 | 43 | 98 | 79 | 0.892 | 0.794 | 0.616 | 0.986 | 0.282 | 0.813 | 0.369 | 0.039 |
| pbmcC_full_seed0 | 15.316 | 62 | 43 | 98 | 79 | 0.888 | 0.785 | 0.623 | 0.971 | 0.276 | 0.801 | 0.361 | 0.035 |
| pbmcC_fold0_seed1 | 17.345 | 78 | 71 | 78 | 71 | 0.894 | 0.837 | 0.625 | 0.988 | 0.301 | 0.806 | 0.369 | 0.037 |
| pbmcC_fold0_seed2 | 11.052 | 52 | 37 | 77 | 70 | 0.887 | 0.785 | 0.615 | 0.976 | 0.221 | 0.768 | 0.359 | 0.047 |
| pbmcC_fold1_seed1 | 12.863 | 78 | 71 | 78 | 71 | 0.894 | 0.799 | 0.620 | 0.990 | 0.302 | 0.801 | 0.365 | 0.037 |
| pbmcC_fold1_seed2 | 11.688 | 52 | 37 | 77 | 70 | 0.888 | 0.797 | 0.619 | 0.974 | 0.280 | 0.800 | 0.361 | 0.039 |
| pbmcC_fold2_seed1 | 12.737 | 78 | 71 | 78 | 71 | 0.889 | 0.837 | 0.625 | 0.989 | 0.293 | 0.808 | 0.363 | 0.040 |
| pbmcC_fold2_seed2 | 11.782 | 52 | 37 | 77 | 70 | 0.892 | 0.791 | 0.612 | 0.987 | 0.302 | 0.810 | 0.373 | 0.037 |
| pbmcC_fold3_seed1 | 11.664 | 78 | 71 | 78 | 71 | 0.896 | 0.794 | 0.620 | 0.989 | 0.287 | 0.816 | 0.368 | 0.038 |
| pbmcC_fold3_seed2 | 10.585 | 52 | 37 | 77 | 70 | 0.885 | 0.789 | 0.621 | 0.986 | 0.280 | 0.802 | 0.358 | 0.040 |
| pbmcC_fold4_seed1 | 12.105 | 78 | 71 | 78 | 71 | 0.887 | 0.780 | 0.619 | 0.977 | 0.296 | 0.798 | 0.367 | 0.038 |
| pbmcC_fold4_seed2 | 10.511 | 52 | 37 | 77 | 70 | 0.889 | 0.789 | 0.616 | 0.979 | 0.306 | 0.816 | 0.371 | 0.037 |
| pbmcC_full_seed1 | 18.202 | 78 | 71 | 78 | 71 | 0.888 | 0.782 | 0.610 | 0.960 | 0.284 | 0.775 | 0.362 | 0.053 |
| pbmcC_full_seed2 | 10.885 | 52 | 37 | 77 | 70 | 0.890 | 0.785 | 0.621 | 0.985 | 0.319 | 0.830 | 0.370 | 0.037 |
| pbmc_fold0_seed0 | 11.286 | 62 | 43 | 98 | 79 | 0.886 | 0.782 | 0.621 | 0.976 | 0.257 | 0.796 | 0.362 | 0.038 |
| pbmc_fold0_seed1 | 11.641 | 78 | 71 | 78 | 71 | 0.887 | 0.797 | 0.620 | 0.978 | 0.269 | 0.798 | 0.356 | 0.037 |
| pbmc_fold0_seed2 | 10.579 | 52 | 45 | 77 | 70 | 0.889 | 0.788 | 0.618 | 0.991 | 0.273 | 0.809 | 0.365 | 0.039 |
| pbmc_fold1_seed0 | 12.155 | 62 | 43 | 98 | 79 | 0.896 | 0.789 | 0.624 | 0.990 | 0.292 | 0.810 | 0.364 | 0.038 |
| pbmc_fold1_seed1 | 13.148 | 78 | 71 | 78 | 71 | 0.892 | 0.814 | 0.618 | 0.980 | 0.295 | 0.816 | 0.359 | 0.035 |
| pbmc_fold1_seed2 | 9.457 | 52 | 45 | 77 | 70 | 0.894 | 0.790 | 0.621 | 0.985 | 0.295 | 0.820 | 0.372 | 0.036 |
| pbmc_fold2_seed0 | 12.228 | 62 | 43 | 98 | 79 | 0.890 | 0.782 | 0.622 | 0.980 | 0.281 | 0.803 | 0.357 | 0.047 |
| pbmc_fold2_seed1 | 10.855 | 78 | 71 | 78 | 71 | 0.887 | 0.784 | 0.611 | 0.956 | 0.300 | 0.780 | 0.375 | 0.051 |
| pbmc_fold2_seed2 | 10.980 | 52 | 45 | 77 | 70 | 0.891 | 0.803 | 0.621 | 0.988 | 0.306 | 0.813 | 0.371 | 0.037 |
| pbmc_fold3_seed0 | 11.271 | 62 | 43 | 98 | 79 | 0.889 | 0.777 | 0.614 | 0.981 | 0.284 | 0.810 | 0.365 | 0.038 |
| pbmc_fold3_seed1 | 10.505 | 78 | 71 | 78 | 71 | 0.891 | 0.780 | 0.615 | 0.986 | 0.281 | 0.807 | 0.369 | 0.037 |
| pbmc_fold3_seed2 | 11.041 | 77 | 64 | 77 | 70 | 0.891 | 0.778 | 0.616 | 0.974 | 0.298 | 0.812 | 0.367 | 0.038 |
| pbmc_fold4_seed0 | 10.902 | 62 | 43 | 98 | 79 | 0.890 | 0.785 | 0.607 | 0.989 | 0.235 | 0.774 | 0.363 | 0.044 |
| pbmc_fold4_seed1 | 11.423 | 78 | 71 | 78 | 71 | 0.889 | 0.779 | 0.620 | 0.985 | 0.271 | 0.808 | 0.370 | 0.051 |
| pbmc_fold4_seed2 | 9.301 | 52 | 45 | 77 | 70 | 0.889 | 0.780 | 0.617 | 0.984 | 0.300 | 0.809 | 0.367 | 0.038 |
| pbmc_full_seed0 | 12.589 | 62 | 43 | 98 | 79 | 0.886 | 0.776 | 0.605 | 0.985 | 0.264 | 0.782 | 0.364 | 0.038 |
| pbmc_full_seed1 | 12.204 | 78 | 71 | 78 | 71 | 0.889 | 0.782 | 0.617 | 0.983 | 0.265 | 0.795 | 0.370 | 0.040 |
| pbmc_full_seed2 | 12.017 | 52 | 45 | 77 | 70 | 0.892 | 0.800 | 0.616 | 0.985 | 0.303 | 0.812 | 0.369 | 0.037 |

### Fold models minus matched full-graph model (mean over 5 folds), per seed

| graph | seed | MAP | NMI | ASW ct | GC | SAS | ASW omics | NC | FOSCTTM↓ |
|---|---|---|---|---|---|---|---|---|---|
| corrupted | 0 | -0.003 | 0.002 | -0.013 | -0.001 | -0.019 | -0.021 | 0.004 | 0.006 |
| corrupted | 1 | 0.004 | 0.027 | 0.011 | 0.027 | 0.012 | 0.031 | 0.004 | -0.015 |
| corrupted | 2 | -0.002 | 0.005 | -0.004 | -0.004 | -0.042 | -0.030 | -0.005 | 0.003 |
| original | 0 | 0.004 | 0.007 | 0.013 | -0.002 | 0.005 | 0.017 | -0.002 | 0.003 |
| original | 1 | -0.000 | 0.009 | -0.001 | -0.006 | 0.018 | 0.007 | -0.004 | 0.003 |
| original | 2 | -0.002 | -0.013 | 0.002 | -0.000 | -0.008 | 0.001 | -0.001 | 0.000 |

### Per-seed AUROC, S_heldout vs S_insample (each seed's own models)

| label | stratum | seed | S_heldout | S_insample | heldout_minus_insample |
|---|---|---|---|---|---|
| eqtl | overall | 0 | 0.580 | 0.484 | 0.096 |
| eqtl | overall | 1 | 0.578 | 0.480 | 0.098 |
| eqtl | overall | 2 | 0.580 | 0.487 | 0.093 |
| eqtl | bin [0,2kb) | 0 | 0.528 | 0.500 | 0.028 |
| eqtl | bin [0,2kb) | 1 | 0.527 | 0.491 | 0.036 |
| eqtl | bin [0,2kb) | 2 | 0.524 | 0.505 | 0.019 |
| eqtl | bin [2,10kb) | 0 | 0.556 | 0.458 | 0.098 |
| eqtl | bin [2,10kb) | 1 | 0.554 | 0.454 | 0.100 |
| eqtl | bin [2,10kb) | 2 | 0.552 | 0.457 | 0.094 |
| eqtl | bin [10,50kb) | 0 | 0.572 | 0.436 | 0.136 |
| eqtl | bin [10,50kb) | 1 | 0.569 | 0.435 | 0.134 |
| eqtl | bin [10,50kb) | 2 | 0.582 | 0.441 | 0.141 |
| eqtl | bin [50,150kb) | 0 | 0.551 | 0.446 | 0.104 |
| eqtl | bin [50,150kb) | 1 | 0.544 | 0.437 | 0.107 |
| eqtl | bin [50,150kb) | 2 | 0.547 | 0.443 | 0.104 |
| eqtl | bin >=150kb | 0 | 0.559 | 0.500 | 0.059 |
| eqtl | bin >=150kb | 1 | 0.562 | 0.492 | 0.069 |
| eqtl | bin >=150kb | 2 | 0.559 | 0.511 | 0.048 |
| eqtl | within-gene | 0 | 0.637 | 0.398 | 0.239 |
| eqtl | within-gene | 1 | 0.642 | 0.398 | 0.244 |
| eqtl | within-gene | 2 | 0.630 | 0.400 | 0.229 |
| pchic | overall | 0 | 0.521 | 0.549 | -0.028 |
| pchic | overall | 1 | 0.525 | 0.545 | -0.019 |
| pchic | overall | 2 | 0.518 | 0.550 | -0.031 |
| pchic | bin [10,50kb) | 0 | 0.507 | 0.559 | -0.052 |
| pchic | bin [10,50kb) | 1 | 0.515 | 0.559 | -0.044 |
| pchic | bin [10,50kb) | 2 | 0.505 | 0.557 | -0.053 |
| pchic | bin [50,150kb) | 0 | 0.541 | 0.545 | -0.004 |
| pchic | bin [50,150kb) | 1 | 0.545 | 0.541 | 0.004 |
| pchic | bin [50,150kb) | 2 | 0.539 | 0.548 | -0.009 |
| pchic | bin >=150kb | 0 | 0.519 | 0.564 | -0.045 |
| pchic | bin >=150kb | 1 | 0.522 | 0.556 | -0.035 |
| pchic | bin >=150kb | 2 | 0.515 | 0.564 | -0.049 |
| pchic | within-gene | 0 | 0.547 | 0.507 | 0.040 |
| pchic | within-gene | 1 | 0.546 | 0.506 | 0.041 |
| pchic | within-gene | 2 | 0.543 | 0.502 | 0.041 |

Mean ± SD over seeds:

| label | stratum | S_heldout mean | S_heldout std | S_insample mean | S_insample std | heldout_minus_insample mean | heldout_minus_insample std |
|---|---|---|---|---|---|---|---|
| eqtl | overall | 0.579 | 0.001 | 0.484 | 0.004 | 0.096 | 0.003 |
| eqtl | bin [0,2kb) | 0.527 | 0.002 | 0.499 | 0.007 | 0.028 | 0.008 |
| eqtl | bin [2,10kb) | 0.554 | 0.002 | 0.456 | 0.002 | 0.098 | 0.003 |
| eqtl | bin [10,50kb) | 0.574 | 0.007 | 0.437 | 0.003 | 0.137 | 0.003 |
| eqtl | bin [50,150kb) | 0.547 | 0.003 | 0.442 | 0.005 | 0.105 | 0.002 |
| eqtl | bin >=150kb | 0.560 | 0.002 | 0.501 | 0.009 | 0.059 | 0.011 |
| eqtl | within-gene | 0.636 | 0.006 | 0.399 | 0.001 | 0.237 | 0.007 |
| pchic | overall | 0.522 | 0.004 | 0.548 | 0.003 | -0.026 | 0.006 |
| pchic | bin [10,50kb) | 0.509 | 0.006 | 0.559 | 0.001 | -0.050 | 0.005 |
| pchic | bin [50,150kb) | 0.541 | 0.003 | 0.545 | 0.003 | -0.003 | 0.006 |
| pchic | bin >=150kb | 0.518 | 0.004 | 0.561 | 0.004 | -0.043 | 0.007 |
| pchic | within-gene | 0.546 | 0.002 | 0.505 | 0.002 | 0.041 | 0.000 |

### Step 3: AUROC [95% CI] vs external truth

**pchic**

| stratum | n | pos | pos_rate | S_heldout | S_insample | distance | metacell_corr | random |
|---|---|---|---|---|---|---|---|---|
| overall | 8338 | 2255 | 0.270 | 0.522 [0.489, 0.551] | 0.549 [0.519, 0.577] | 0.474 [0.438, 0.511] | 0.560 [0.529, 0.589] | 0.501 [0.487, 0.515] |
| bin [10,50kb) | 2476 | 499 | 0.202 | 0.509 [0.463, 0.553] | 0.560 [0.509, 0.611] | 0.475 [0.439, 0.513] | 0.580 [0.530, 0.632] | 0.506 [0.478, 0.535] |
| bin [50,150kb) | 3006 | 992 | 0.330 | 0.542 [0.501, 0.579] | 0.545 [0.507, 0.584] | 0.461 [0.427, 0.495] | 0.567 [0.527, 0.606] | 0.497 [0.476, 0.519] |
| bin >=150kb | 2856 | 764 | 0.268 | 0.519 [0.463, 0.570] | 0.562 [0.525, 0.599] | 0.616 [0.559, 0.675] | 0.548 [0.500, 0.597] | 0.500 [0.475, 0.523] |
| within-gene | 311 |  |  | 0.544 [0.512, 0.578] | 0.503 [0.472, 0.537] | 0.327 [0.290, 0.363] | 0.527 [0.494, 0.560] | 0.507 [0.474, 0.537] |

**eqtl**

| stratum | n | pos | pos_rate | S_heldout | S_insample | distance | metacell_corr | random |
|---|---|---|---|---|---|---|---|---|
| overall | 11223 | 1692 | 0.151 | 0.580 [0.558, 0.604] | 0.483 [0.463, 0.504] | 0.670 [0.644, 0.695] | 0.604 [0.577, 0.627] | 0.511 [0.495, 0.526] |
| bin [0,2kb) | 1347 | 414 | 0.307 | 0.527 [0.494, 0.560] | 0.499 [0.467, 0.534] | 0.535 [0.514, 0.556] | 0.544 [0.508, 0.576] | 0.528 [0.495, 0.562] |
| bin [2,10kb) | 986 | 214 | 0.217 | 0.555 [0.511, 0.603] | 0.456 [0.409, 0.501] | 0.492 [0.448, 0.530] | 0.585 [0.529, 0.639] | 0.513 [0.474, 0.556] |
| bin [10,50kb) | 2578 | 457 | 0.177 | 0.575 [0.541, 0.610] | 0.436 [0.401, 0.472] | 0.526 [0.492, 0.558] | 0.618 [0.580, 0.657] | 0.510 [0.482, 0.541] |
| bin [50,150kb) | 3229 | 420 | 0.130 | 0.548 [0.505, 0.588] | 0.442 [0.404, 0.478] | 0.548 [0.508, 0.586] | 0.593 [0.545, 0.633] | 0.508 [0.477, 0.540] |
| bin >=150kb | 3083 | 187 | 0.061 | 0.560 [0.497, 0.628] | 0.501 [0.442, 0.554] | 0.560 [0.492, 0.630] | 0.616 [0.540, 0.688] | 0.492 [0.453, 0.536] |
| within-gene | 476 |  |  | 0.634 [0.604, 0.662] | 0.401 [0.374, 0.427] | 0.653 [0.624, 0.681] | 0.656 [0.629, 0.682] | 0.515 [0.487, 0.539] |


### Step 4: AUROC [95% CI], original (positive) vs inserted decoy, scores averaged over 3 seeds

**all**

| stratum | n | pos | S_heldout | S_insample | distance | metacell_corr | random |
|---|---|---|---|---|---|---|---|
| overall | 13493 | 10120 | 0.631 [0.616, 0.644] | 0.607 [0.594, 0.620] | 0.666 [0.653, 0.678] | 0.620 [0.602, 0.637] | 0.512 [0.501, 0.523] |
| bin [2,10kb) | 1152 | 1001 | 0.599 [0.548, 0.647] | 0.573 [0.517, 0.627] | 0.578 [0.531, 0.624] | 0.540 [0.485, 0.591] | 0.501 [0.448, 0.548] |
| bin [10,50kb) | 3095 | 2355 | 0.572 [0.546, 0.598] | 0.570 [0.543, 0.594] | 0.554 [0.531, 0.578] | 0.559 [0.531, 0.587] | 0.507 [0.484, 0.529] |
| bin [50,150kb) | 3726 | 2622 | 0.611 [0.585, 0.636] | 0.597 [0.574, 0.619] | 0.491 [0.467, 0.513] | 0.618 [0.591, 0.646] | 0.510 [0.489, 0.529] |
| bin >=150kb | 3835 | 2457 | 0.610 [0.579, 0.640] | 0.598 [0.571, 0.623] | 0.554 [0.530, 0.577] | 0.637 [0.607, 0.668] | 0.516 [0.496, 0.534] |
| within-gene | 924 |  | 0.616 [0.596, 0.635] | 0.566 [0.547, 0.585] | 0.708 [0.694, 0.722] | 0.635 [0.615, 0.654] | 0.517 [0.497, 0.534] |

**decoy_peak_previously_modelled**

| stratum | n | pos | S_heldout | S_insample | distance | metacell_corr | random |
|---|---|---|---|---|---|---|---|
| overall | 10467 | 10120 | 0.580 [0.535, 0.626] | 0.706 [0.667, 0.743] | 0.737 [0.699, 0.774] | 0.607 [0.556, 0.658] | 0.525 [0.495, 0.553] |
| bin [2,10kb) | 1008 | 1001 | 0.413 [0.119, 0.669] | 0.696 [0.345, 0.951] | 0.511 [0.277, 0.714] | 0.629 [0.209, 0.946] | 0.294 [0.093, 0.525] |
| bin [10,50kb) | 2411 | 2355 | 0.433 [0.348, 0.524] | 0.621 [0.546, 0.696] | 0.561 [0.469, 0.649] | 0.510 [0.431, 0.588] | 0.496 [0.424, 0.568] |
| bin [50,150kb) | 2708 | 2622 | 0.508 [0.427, 0.593] | 0.671 [0.605, 0.737] | 0.521 [0.450, 0.591] | 0.567 [0.488, 0.659] | 0.512 [0.447, 0.570] |
| bin >=150kb | 2655 | 2457 | 0.583 [0.519, 0.647] | 0.700 [0.639, 0.756] | 0.579 [0.515, 0.639] | 0.620 [0.550, 0.688] | 0.541 [0.500, 0.580] |
| within-gene | 162 |  | 0.575 [0.527, 0.624] | 0.672 [0.629, 0.711] | 0.688 [0.645, 0.730] | 0.615 [0.567, 0.668] | 0.518 [0.476, 0.562] |

Per seed, held-out minus in-sample AUROC:

| subset | stratum | seed 0 | seed 1 | seed 2 |
|---|---|---|---|---|
| all | overall | +0.021 | +0.024 | +0.023 |
| all | bin [2,10kb) | +0.017 | +0.032 | +0.026 |
| all | bin [10,50kb) | -0.000 | +0.001 | +0.004 |
| all | bin [50,150kb) | +0.011 | +0.015 | +0.014 |
| all | bin >=150kb | +0.009 | +0.013 | +0.014 |
| all | within-gene | +0.042 | +0.051 | +0.051 |
| decoy_peak_previously_modelled | overall | -0.126 | -0.129 | -0.120 |
| decoy_peak_previously_modelled | bin [2,10kb) | -0.288 | -0.294 | -0.264 |
| decoy_peak_previously_modelled | bin [10,50kb) | -0.201 | -0.182 | -0.179 |
| decoy_peak_previously_modelled | bin [50,150kb) | -0.163 | -0.159 | -0.159 |
| decoy_peak_previously_modelled | bin >=150kb | -0.114 | -0.123 | -0.111 |
| decoy_peak_previously_modelled | within-gene | -0.097 | -0.084 | -0.090 |

**Degree-matched comparison (post hoc).** Degree = number of genes linked to the peak in the corrupted graph.

| subset | stratum | n | decoys | S_heldout | S_insample | held-out − in-sample |
|---|---|---|---|---|---|---|
| degree 1, all decoys | overall | 12491 | 2993 | 0.629 [0.614, 0.643] | 0.593 [0.579, 0.608] | +0.036 [+0.019, +0.051] |
| degree 1, all decoys | bin [2,10kb) | 1073 | 144 | 0.596 [0.551, 0.648] | 0.572 [0.520, 0.627] | +0.024 [-0.039, +0.093] |
| degree 1, all decoys | bin [10,50kb) | 2898 | 676 | 0.579 [0.552, 0.605] | 0.567 [0.541, 0.592] | +0.011 [-0.019, +0.044] |
| degree 1, all decoys | bin [50,150kb) | 3496 | 1000 | 0.616 [0.592, 0.642] | 0.590 [0.567, 0.613] | +0.026 [-0.003, +0.052] |
| degree 1, all decoys | bin >=150kb | 3477 | 1173 | 0.603 [0.571, 0.633] | 0.573 [0.545, 0.599] | +0.030 [-0.000, +0.057] |
| degree 1, all decoys | within-gene | 872 |  | 0.623 [0.603, 0.641] | 0.554 [0.533, 0.575] | +0.070 [+0.047, +0.092] |
| degree >=2, all decoys | overall | 1002 | 380 | 0.711 [0.671, 0.752] | 0.723 [0.681, 0.767] | -0.012 [-0.042, +0.015] |
| degree >=2, all decoys | bin [2,10kb) | 79 | 7 | 0.591 [0.241, 0.880] | 0.681 [0.267, 0.948] | -0.089 [-0.181, +0.046] |
| degree >=2, all decoys | bin [10,50kb) | 197 | 64 | 0.556 [0.458, 0.643] | 0.594 [0.501, 0.685] | -0.038 [-0.104, +0.020] |
| degree >=2, all decoys | bin [50,150kb) | 230 | 104 | 0.650 [0.551, 0.740] | 0.660 [0.569, 0.744] | -0.010 [-0.077, +0.057] |
| degree >=2, all decoys | bin >=150kb | 358 | 205 | 0.759 [0.687, 0.819] | 0.761 [0.691, 0.826] | -0.002 [-0.058, +0.047] |
| degree >=2, all decoys | within-gene | 77 |  | 0.617 [0.534, 0.700] | 0.632 [0.546, 0.714] | -0.015 [-0.106, +0.080] |
| degree 1, decoy peak modelled before | overall | 9563 | 65 | 0.651 [0.574, 0.726] | 0.632 [0.569, 0.697] | +0.019 [-0.068, +0.101] |
| degree 1, decoy peak modelled before | bin [2,10kb) | 931 | 2 | 0.526 [0.163, 0.885] | 0.846 [0.701, 0.978] | -0.320 [-0.565, -0.083] |
| degree 1, decoy peak modelled before | bin [10,50kb) | 2232 | 10 | 0.667 [0.471, 0.842] | 0.704 [0.597, 0.814] | -0.037 [-0.188, +0.125] |
| degree 1, decoy peak modelled before | bin [50,150kb) | 2514 | 18 | 0.629 [0.448, 0.851] | 0.595 [0.450, 0.734] | +0.034 [-0.143, +0.260] |
| degree 1, decoy peak modelled before | bin >=150kb | 2339 | 35 | 0.589 [0.506, 0.674] | 0.573 [0.484, 0.671] | +0.016 [-0.108, +0.128] |
| degree 1, decoy peak modelled before | within-gene | 50 |  | 0.630 [0.547, 0.716] | 0.584 [0.501, 0.679] | +0.046 [-0.056, +0.148] |
| degree 2, decoy peak modelled before | overall | 874 | 269 | 0.702 [0.649, 0.754] | 0.725 [0.669, 0.776] | -0.023 [-0.057, +0.007] |
| degree 2, decoy peak modelled before | bin [2,10kb) | 75 | 5 | 0.463 [0.000, 0.812] | 0.603 [0.000, 1.000] | -0.140 [-0.250, +0.000] |
| degree 2, decoy peak modelled before | bin [10,50kb) | 173 | 44 | 0.505 [0.391, 0.623] | 0.577 [0.467, 0.688] | -0.072 [-0.158, -0.001] |
| degree 2, decoy peak modelled before | bin [50,150kb) | 183 | 61 | 0.635 [0.539, 0.728] | 0.689 [0.588, 0.787] | -0.055 [-0.133, +0.018] |
| degree 2, decoy peak modelled before | bin >=150kb | 309 | 159 | 0.756 [0.675, 0.827] | 0.749 [0.667, 0.827] | +0.007 [-0.054, +0.060] |
| degree 2, decoy peak modelled before | within-gene | 52 |  | 0.650 [0.552, 0.744] | 0.625 [0.526, 0.726] | +0.025 [-0.093, +0.144] |
| degree >=2, decoy peak modelled before | overall | 904 | 282 | 0.698 [0.648, 0.743] | 0.722 [0.674, 0.768] | -0.024 [-0.055, +0.008] |
| degree >=2, decoy peak modelled before | bin [2,10kb) | 77 | 5 | 0.467 [0.000, 0.817] | 0.603 [0.000, 1.000] | -0.136 [-0.234, +0.000] |
| degree >=2, decoy peak modelled before | bin [10,50kb) | 179 | 46 | 0.508 [0.397, 0.619] | 0.577 [0.468, 0.680] | -0.068 [-0.139, -0.003] |
| degree >=2, decoy peak modelled before | bin [50,150kb) | 194 | 68 | 0.628 [0.532, 0.722] | 0.678 [0.580, 0.768] | -0.050 [-0.120, +0.020] |
| degree >=2, decoy peak modelled before | bin >=150kb | 316 | 163 | 0.752 [0.671, 0.823] | 0.750 [0.671, 0.821] | +0.002 [-0.060, +0.057] |
| degree >=2, decoy peak modelled before | within-gene | 56 |  | 0.622 [0.526, 0.710] | 0.636 [0.542, 0.727] | -0.014 [-0.133, +0.096] |

### Step 3 paired AUROC differences [95% CI] (bootstrap over genes)

| label | stratum | S_heldout - S_insample | S_heldout - distance | S_heldout - metacell_corr | S_insample - distance | S_insample - metacell_corr |
|---|---|---|---|---|---|---|
| eqtl | bin >=150kb | +0.059 [-0.004, +0.123] | +0.000 [-0.101, +0.099] | -0.056 [-0.118, +0.006] | -0.059 [-0.136, +0.010] | -0.116 [-0.194, -0.039] |
| eqtl | bin [0,2kb) | +0.028 [-0.006, +0.060] | -0.008 [-0.047, +0.032] | -0.017 [-0.050, +0.017] | -0.036 [-0.076, +0.007] | -0.045 [-0.083, -0.006] |
| eqtl | bin [10,50kb) | +0.139 [+0.103, +0.171] | +0.049 [+0.002, +0.097] | -0.043 [-0.084, +0.002] | -0.090 [-0.137, -0.042] | -0.182 [-0.227, -0.136] |
| eqtl | bin [2,10kb) | +0.099 [+0.048, +0.151] | +0.063 [+0.009, +0.117] | -0.030 [-0.084, +0.021] | -0.035 [-0.092, +0.023] | -0.129 [-0.188, -0.072] |
| eqtl | bin [50,150kb) | +0.106 [+0.071, +0.144] | -0.001 [-0.056, +0.049] | -0.045 [-0.087, -0.002] | -0.106 [-0.156, -0.056] | -0.151 [-0.192, -0.108] |
| eqtl | overall | +0.097 [+0.076, +0.119] | -0.090 [-0.119, -0.060] | -0.023 [-0.047, +0.002] | -0.187 [-0.215, -0.158] | -0.120 [-0.144, -0.096] |
| eqtl | within-gene | +0.233 [+0.199, +0.266] | -0.019 [-0.058, +0.020] | -0.022 [-0.055, +0.010] | -0.252 [-0.293, -0.211] | -0.255 [-0.289, -0.219] |
| pchic | bin >=150kb | -0.043 [-0.099, +0.006] | -0.098 [-0.182, -0.014] | -0.030 [-0.091, +0.027] | -0.054 [-0.117, +0.009] | +0.014 [-0.030, +0.054] |
| pchic | bin [10,50kb) | -0.051 [-0.104, +0.001] | +0.034 [-0.024, +0.097] | -0.071 [-0.120, -0.024] | +0.085 [+0.021, +0.153] | -0.020 [-0.081, +0.040] |
| pchic | bin [50,150kb) | -0.003 [-0.039, +0.033] | +0.082 [+0.034, +0.129] | -0.025 [-0.063, +0.012] | +0.085 [+0.040, +0.132] | -0.022 [-0.057, +0.014] |
| pchic | overall | -0.027 [-0.059, +0.004] | +0.048 [+0.001, +0.090] | -0.038 [-0.071, -0.006] | +0.075 [+0.036, +0.113] | -0.011 [-0.038, +0.017] |
| pchic | within-gene | +0.040 [-0.005, +0.083] | +0.217 [+0.172, +0.261] | +0.017 [-0.020, +0.053] | +0.177 [+0.129, +0.225] | -0.023 [-0.070, +0.023] |

### Step 4 paired AUROC differences [95% CI], 3 seeds

| subset | stratum | S_heldout - S_insample | S_heldout - metacell_corr | S_insample - metacell_corr |
|---|---|---|---|---|
| all | overall | +0.023 [+0.009, +0.038] | +0.011 [-0.007, +0.030] | -0.013 [-0.031, +0.005] |
| all | bin [2,10kb) | +0.026 [-0.045, +0.092] | +0.059 [-0.003, +0.117] | +0.033 [-0.029, +0.103] |
| all | bin [10,50kb) | +0.002 [-0.029, +0.033] | +0.013 [-0.018, +0.044] | +0.012 [-0.019, +0.042] |
| all | bin [50,150kb) | +0.014 [-0.013, +0.040] | -0.008 [-0.036, +0.024] | -0.021 [-0.051, +0.009] |
| all | bin >=150kb | +0.012 [-0.016, +0.039] | -0.027 [-0.060, +0.006] | -0.039 [-0.070, -0.006] |
| all | within-gene | +0.050 [+0.029, +0.069] | -0.020 [-0.041, +0.001] | -0.069 [-0.092, -0.045] |
| decoy_peak_previously_modelled | overall | -0.126 [-0.156, -0.099] | -0.027 [-0.067, +0.013] | +0.099 [+0.058, +0.137] |
| decoy_peak_previously_modelled | bin [2,10kb) | -0.283 [-0.407, -0.112] | -0.216 [-0.340, -0.011] | +0.067 [-0.089, +0.344] |
| decoy_peak_previously_modelled | bin [10,50kb) | -0.188 [-0.253, -0.125] | -0.078 [-0.164, +0.013] | +0.111 [+0.048, +0.183] |
| decoy_peak_previously_modelled | bin [50,150kb) | -0.163 [-0.221, -0.105] | -0.059 [-0.144, +0.026] | +0.104 [+0.024, +0.185] |
| decoy_peak_previously_modelled | bin >=150kb | -0.117 [-0.162, -0.074] | -0.037 [-0.096, +0.022] | +0.080 [+0.021, +0.137] |
| decoy_peak_previously_modelled | within-gene | -0.096 [-0.142, -0.047] | -0.040 [-0.092, +0.010] | +0.057 [-0.006, +0.116] |
