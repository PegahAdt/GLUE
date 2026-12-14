#!/bin/bash
#SBATCH --job-name=abl2x2_prep
#SBATCH --account=def-chauvec
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --output=/scratch/paa40/glue_thesis_exp/ablation2x2/outputs/logs/prepare_%x_%j.out
# Usage: sbatch prepare.sbatch <shareseq|pbmc>
set -euo pipefail
source /scratch/paa40/glue_thesis_exp/ablation2x2/repo/thesis_exp/ablation2x2/slurm/job_env.sh
python -u "$REPO/thesis_exp/ablation2x2/prepare.py" "$1"
