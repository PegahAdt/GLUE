#!/bin/bash
# Pair-precision sweep worker. Submit with submit.sh (sets --array, --job-name, dependencies).
# GPU/account syntax copied from Pegah's recent successful M7 jobs (sacct 10487415: def-chauvec_gpu,
# gres/gpu:nvidia_h100_80gb_hbm3_1g.10gb=1, cpu=4, mem=20G, ~30 min each).
#SBATCH --account=def-chauvec_gpu
#SBATCH --gres=gpu:nvidia_h100_80gb_hbm3_1g.10gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=03:00:00
#SBATCH --output=/scratch/%u/glue_thesis_exp/pairprecision/outputs/logs/%x_%A_%a.out
set -euo pipefail
MANIFEST=$1
BASE=/scratch/$USER/glue_thesis_exp/pairprecision
REPO=$BASE/repo
bash "$REPO/thesis_exp/pairprecision/build_venv.sh" "$SLURM_TMPDIR/env"
source "$REPO/thesis_exp/pairprecision/env.sh"
nvidia-smi -L || true
cd "$REPO"
python -u -m thesis_exp.pairprecision.run --manifest "$MANIFEST" --index "$SLURM_ARRAY_TASK_ID"
