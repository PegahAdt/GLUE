#!/bin/bash
#SBATCH --job-name=abl2x2_train
#SBATCH --account=def-chauvec
#SBATCH --time=06:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --gpus=nvidia_h100_80gb_hbm3_1g.10gb:1
#SBATCH --output=/scratch/paa40/glue_thesis_exp/ablation2x2/outputs/logs/%x_%A_%a.out
# Usage: sbatch --array=1-N%8 train_array.sbatch <manifest.txt>   (1-based line numbers)
set -euo pipefail
cfg=$(sed -n "${SLURM_ARRAY_TASK_ID}p" "$1")
nvidia-smi -L || true
bash /scratch/paa40/glue_thesis_exp/ablation2x2/repo/thesis_exp/ablation2x2/slurm/run_configs.sh "$cfg"
