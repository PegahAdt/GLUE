#!/bin/bash
#SBATCH --account=def-chauvec
#SBATCH --gres=gpu:nvidia_h100_80gb_hbm3_1g.10gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=20G
#SBATCH --time=02:30:00
#SBATCH --job-name=heldout_train
#SBATCH --output=/scratch/%u/glue_thesis_exp/heldout/outputs/logs/%x_%A_%a.log
# Usage: sbatch run_one.sh CONFIG.json            (single run)
#        sbatch --array=0-N%8 run_one.sh LIST.txt  (one config path per line; line = SLURM_ARRAY_TASK_ID+1)
# PER_TASK=n (env, default 1): each array task runs n consecutive list lines, one after another.
# The Python environment is built per job in $SLURM_TMPDIR from requirements.txt (Alliance wheelhouse).
set -euo pipefail
REPO=/scratch/$USER/glue_thesis_exp/heldout/repo
module load python/3.11.5 scipy-stack/2026a bedtools/2.31.0 igraph/0.10.16
virtualenv -q --no-download "$SLURM_TMPDIR/env"
source "$SLURM_TMPDIR/env/bin/activate"
pip install -q --no-index --upgrade pip
pip install -q --no-index -r "$REPO/thesis_exp/heldout/requirements.txt"
pip install -q --no-index --no-deps -e "$REPO"
export HELDOUT_OUT=/scratch/$USER/glue_thesis_exp/heldout/outputs PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
N=${PER_TASK:-1}
if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then mapfile -t CFGS < <(sed -n "$((SLURM_ARRAY_TASK_ID*N+1)),$(((SLURM_ARRAY_TASK_ID+1)*N))p" "$1"); else CFGS=("$1"); fi
nvidia-smi -L || true
pip freeze --local > "$SLURM_TMPDIR/freeze.txt"; module -t list 2> "$SLURM_TMPDIR/modules.txt"
for CFG in "${CFGS[@]}"; do
echo "config: $CFG"
python "$REPO/thesis_exp/heldout/train.py" "$CFG"
RUN=$(python -c "import json,sys,pathlib,os;c=json.load(open(sys.argv[1]));print(pathlib.Path(c.get('out_root', os.environ['HELDOUT_OUT']+'/runs'))/c['run_name'])" "$CFG")
cp "$SLURM_TMPDIR/freeze.txt" "$RUN/pip_freeze.txt"; cp "$SLURM_TMPDIR/modules.txt" "$RUN/module_list.txt"
done
