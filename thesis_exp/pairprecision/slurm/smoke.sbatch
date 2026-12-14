#!/bin/bash
# Smoke test: build input cache, then every arm of S1 and S2 at seed 0, 2,000 training cells, 3 epochs/phase.
#SBATCH --account=def-chauvec_gpu
#SBATCH --gres=gpu:nvidia_h100_80gb_hbm3_1g.10gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --job-name=pp_smoke
#SBATCH --output=/scratch/%u/glue_thesis_exp/pairprecision/outputs/logs/%x_%j.out
set -euo pipefail
BASE=/scratch/$USER/glue_thesis_exp/pairprecision
REPO=$BASE/repo
bash "$REPO/thesis_exp/pairprecision/build_venv.sh" "$SLURM_TMPDIR/env"
source "$REPO/thesis_exp/pairprecision/env.sh"
nvidia-smi -L || true
cd "$REPO"
pip freeze > "$PP_OUT/pip_freeze_job.txt"; module list 2>&1 | tee "$PP_OUT/module_list_job.txt"
python -u -c "from thesis_exp.pairprecision import data as D; import json; print(json.dumps(D.build_cache(), indent=1))" | tee "$PP_OUT/inputs_cache.json"
python -u -m pytest -q tests/thesis_exp/pairprecision
M=thesis_exp/pairprecision/configs/manifest_smoke.csv
n=$(( $(wc -l < $M) - 1 ))
for i in $(seq 0 $((n-1))); do
  python -u -m thesis_exp.pairprecision.run --manifest $M --index $i
done
