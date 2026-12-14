#!/bin/bash
#SBATCH --account=def-chauvec
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --job-name=heldout_post
#SBATCH --output=/scratch/%u/glue_thesis_exp/heldout/outputs/logs/%x_%j.log
# Usage: sbatch run_post.sh RUNS_ROOT TAG "SEEDS" B [main|corrupt|both]
#   scores + external-truth evaluation (main) and/or original-vs-decoy evaluation (corrupt). CPU only.
set -euo pipefail
RUNS=$1; TAG=$2; SEEDS=$3; B=$4; WHAT=${5:-both}
REPO=/scratch/$USER/glue_thesis_exp/heldout/repo; H=$REPO/thesis_exp/heldout
module load python/3.11.5 scipy-stack/2026a bedtools/2.31.0 igraph/0.10.16
virtualenv -q --no-download "$SLURM_TMPDIR/env"; source "$SLURM_TMPDIR/env/bin/activate"
pip install -q --no-index --upgrade pip; pip install -q --no-index -r $H/requirements.txt; pip install -q --no-index --no-deps -e $REPO
export HELDOUT_OUT=/scratch/$USER/glue_thesis_exp/heldout/outputs PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
O=$HELDOUT_OUT/analysis/$TAG; mkdir -p $O
if [[ $WHAT != corrupt ]]; then
  python $H/scores.py --runs-root $RUNS --prefix pbmc --seeds $SEEDS --out $O/scores_pbmc.csv
  python $H/evaluate_scores.py $O/scores_pbmc.csv $O/step3 --B $B
fi
if [[ $WHAT != main ]]; then
  python $H/scores.py --runs-root $RUNS --prefix pbmcC --pairs $H/data/pairs_pbmc_corrupt.csv --seeds $(echo $SEEDS | cut -d' ' -f1) --out $O/scores_pbmc_corrupt.csv
  python $H/step4_evaluate.py $O/scores_pbmc_corrupt.csv $O/step4 --B $B
fi
