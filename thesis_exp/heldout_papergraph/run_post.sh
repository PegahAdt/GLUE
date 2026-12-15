#!/bin/bash
#SBATCH --account=def-chauvec
#SBATCH --cpus-per-task=1
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/%u/glue_thesis_exp/heldout_papergraph/logs/%x_%j.log
# Usage: sbatch run_post.sh main|decoy "SEEDS" [B] [RUNS_ROOT] [OUT]
set -euo pipefail
R=/scratch/$USER/glue_thesis_exp/heldout/repo/thesis_exp; P=/scratch/$USER/glue_thesis_exp/heldout_papergraph
W=$1; S=$2; B=${3:-1000}; RUNS=${4:-$P/runs}; O=${5:-$P/analysis}
source $R/heldout/env.sh; export OMP_NUM_THREADS=1 PYTHONPATH=$R/heldout_papergraph:$R/heldout
[[ $W == main ]] && { X=pg; F=pairs.csv.gz; } || { X=pgD; F=pairs_decoy.csv.gz; }
python $R/heldout/scores.py --runs-root $RUNS --prefix $X --pairs $P/graph/$F --seeds $S --out $O/scores_$W.csv
python $R/heldout_papergraph/evaluate_paper.py $W $O/scores_$W.csv $O $RUNS $B
