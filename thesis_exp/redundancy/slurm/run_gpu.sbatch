#!/bin/bash
#SBATCH --account=def-chauvec
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --gres=gpu:nvidia_h100_80gb_hbm3_1g.10gb:1
#SBATCH --output=/scratch/paa40/glue_thesis_exp/redundancy/outputs/logs/%x-%j.out
# usage: sbatch -J name run_gpu.sbatch <python args...>
source /scratch/paa40/glue_thesis_exp/redundancy/repo/thesis_exp/redundancy/slurm/env.sh
nvidia-smi -L
python -u "$@"
