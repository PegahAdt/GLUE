#!/bin/bash
# Canonical preprocessing (training-cell fits) -> outputs/inputs/{rna,atac}_canonical.h5ad. CPU only.
#SBATCH --account=def-chauvec_cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --job-name=pp_prep
#SBATCH --output=/scratch/%u/glue_thesis_exp/pairprecision/outputs/logs/%x_%j.out
set -euo pipefail
REPO=/scratch/$USER/glue_thesis_exp/pairprecision/repo
bash "$REPO/thesis_exp/pairprecision/build_venv.sh" "$SLURM_TMPDIR/env"
source "$REPO/thesis_exp/pairprecision/env.sh"
cd "$REPO"
python -u -m thesis_exp.pairprecision.canonical_prep
