#!/bin/bash
#SBATCH --account=def-chauvec --cpus-per-task=1 --mem=24G --time=00:40:00 --job-name=heldoutpg_report
#SBATCH --output=/scratch/%u/glue_thesis_exp/heldout_papergraph/logs/%x_%j.log
set -euo pipefail
REPO=/scratch/$USER/glue_thesis_exp/heldout/repo; R=$REPO/thesis_exp
module load python/3.11.5 scipy-stack/2026a bedtools/2.31.0 igraph/0.10.16
virtualenv -q --no-download "$SLURM_TMPDIR/env"; source "$SLURM_TMPDIR/env/bin/activate"
pip install -q --no-index --upgrade pip
pip install -q --no-index -r "$R/heldout/requirements.txt"
pip install -q --no-index --no-deps -e "$REPO"
export PYTHONNOUSERSITE=1 PG_OUT=/scratch/$USER/glue_thesis_exp/heldout_papergraph
export HELDOUT_OUT=/scratch/$USER/glue_thesis_exp/heldout/outputs
export PYTHONPATH=$R/heldout_papergraph:$R/heldout:${PYTHONPATH:-}
cd $R/heldout_papergraph
python config_check.py
python make_report.py
