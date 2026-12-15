#!/bin/bash
#SBATCH --account=def-chauvec --cpus-per-task=1 --mem=32G --time=00:30:00 --job-name=heldout_cfgcheck
#SBATCH --output=/scratch/%u/glue_thesis_exp/heldout/outputs/logs/%x_%j.log
set -euo pipefail
H=/scratch/$USER/glue_thesis_exp/heldout/repo/thesis_exp/heldout; source $H/env.sh
A=$HELDOUT_OUT/analysis/main_decoy3seeds
python $H/step4_degree.py $A/scores_pbmc_corrupt.csv $A/step4_degree
python $H/config_check.py
python $H/summarize.py --analysis $A
cp $A/step4_degree_*.csv $H/results/
