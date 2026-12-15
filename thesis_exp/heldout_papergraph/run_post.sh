#!/bin/bash
#SBATCH --account=def-chauvec
#SBATCH --cpus-per-task=1
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/%u/glue_thesis_exp/heldout_papergraph/logs/%x_%j.log
# Usage: sbatch run_post.sh main|decoy "SEEDS" [B] [RUNS_ROOT] [OUT]
# The Python environment is built per job in $SLURM_TMPDIR (the scratch venv is login-node only).
set -euo pipefail
REPO=/scratch/$USER/glue_thesis_exp/heldout/repo; R=$REPO/thesis_exp; P=/scratch/$USER/glue_thesis_exp/heldout_papergraph
W=$1; S=$2; B=${3:-1000}; RUNS=${4:-$P/runs}; O=${5:-$P/analysis}
module load python/3.11.5 scipy-stack/2026a bedtools/2.31.0 igraph/0.10.16
virtualenv -q --no-download "$SLURM_TMPDIR/env"; source "$SLURM_TMPDIR/env/bin/activate"
pip install -q --no-index --upgrade pip
pip install -q --no-index -r "$R/heldout/requirements.txt"
pip install -q --no-index --no-deps -e "$REPO"
export HELDOUT_OUT=/scratch/$USER/glue_thesis_exp/heldout/outputs PYTHONNOUSERSITE=1 PG_OUT=$P
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
export PYTHONPATH=$R/heldout_papergraph:$R/heldout:${PYTHONPATH:-}  # append: scipy-stack puts numpy on PYTHONPATH
[[ $W == main ]] && { X=pg; F=pairs.csv.gz; } || { X=pgD; F=pairs_decoy.csv.gz; }
mkdir -p "$O"
python $R/heldout/scores.py --runs-root "$RUNS" --prefix $X --pairs $P/graph/$F --seeds $S --out "$O/scores_$W.csv"
python $R/heldout_papergraph/evaluate_paper.py $W "$O/scores_$W.csv" "$O" "$RUNS" "$B"
