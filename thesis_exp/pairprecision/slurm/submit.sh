#!/bin/bash
# Staged launch of the full grid, keeping <= 8 tasks running at once:
#   stage 1: S1_U + S2_U (6 tasks)
#   stage 2: S1_P (27 tasks, %8)  after S1_U ok (needs U embeddings of the same seed) and S2_U finished
#   stage 3: S2_P (12 tasks, %8)  after S2_U ok and S1_P finished
set -euo pipefail
REPO=/scratch/$USER/glue_thesis_exp/pairprecision/repo
C=$REPO/thesis_exp/pairprecision/configs
S=$REPO/thesis_exp/pairprecision/slurm/run_array.sbatch
last() { echo $(( $(wc -l < "$1") - 2 )); }  # last array index (header line excluded)
u1=$(sbatch --parsable --job-name=pp_S1_U --array=0-$(last $C/manifest_S1_U.csv) $S $C/manifest_S1_U.csv)
u2=$(sbatch --parsable --job-name=pp_S2_U --array=0-$(last $C/manifest_S2_U.csv) $S $C/manifest_S2_U.csv)
p1=$(sbatch --parsable --job-name=pp_S1_P --array=0-$(last $C/manifest_S1_P.csv)%8 \
     --dependency=afterok:$u1,afterany:$u2 --kill-on-invalid-dep=yes $S $C/manifest_S1_P.csv)
p2=$(sbatch --parsable --job-name=pp_S2_P --array=0-$(last $C/manifest_S2_P.csv)%8 \
     --dependency=afterok:$u2,afterany:$p1 --kill-on-invalid-dep=yes $S $C/manifest_S2_P.csv)
echo "$(date -Is) S1_U=$u1 S2_U=$u2 S1_P=$p1 S2_P=$p2" | tee -a /scratch/$USER/glue_thesis_exp/pairprecision/outputs/submitted_jobs.txt
