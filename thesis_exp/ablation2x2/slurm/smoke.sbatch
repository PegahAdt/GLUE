#!/bin/bash
#SBATCH --job-name=abl2x2_smoke
#SBATCH --account=def-chauvec
#SBATCH --time=03:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --gpus=nvidia_h100_80gb_hbm3_1g.10gb:1
#SBATCH --output=/scratch/paa40/glue_thesis_exp/ablation2x2/outputs/logs/%x_%j.out
set -euo pipefail
M=${1:-/scratch/paa40/glue_thesis_exp/ablation2x2/repo/thesis_exp/ablation2x2/manifest_smoke.txt}
nvidia-smi -L || true
bash /scratch/paa40/glue_thesis_exp/ablation2x2/repo/thesis_exp/ablation2x2/slurm/run_configs.sh $(cat "$M")
