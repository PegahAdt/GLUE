#!/bin/bash
#SBATCH --account=def-chauvec
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --output=/scratch/paa40/glue_thesis_exp/redundancy/outputs/logs/%x-%j.out
# usage: sbatch -J name run_cpu.sbatch <python -m module args...>
source /scratch/paa40/glue_thesis_exp/redundancy/repo/thesis_exp/redundancy/slurm/env.sh
export CUDA_VISIBLE_DEVICES=""
python -u "$@"
