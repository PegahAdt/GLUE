# Source inside Slurm jobs: builds a job-local venv in $SLURM_TMPDIR from the wheelhouse.
set -euo pipefail
module load StdEnv/2023 python/3.12.4 scipy-stack/2025a arrow/19.0.1
REPO=/scratch/paa40/glue_thesis_exp/redundancy/repo
virtualenv -q --no-download "$SLURM_TMPDIR/env"
source "$SLURM_TMPDIR/env/bin/activate"
pip install -q --no-index --upgrade pip
pip install -q --no-index "pandas<3" "anndata==0.11.4" "scanpy==1.11.5" "zarr<3" torch pyro-ppl pytorch-ignite scanpy anndata muon pybedtools tensorboardX pynvml sparse dill parse pytest
# igraph>=0.10 / leidenalg are not in the wheelhouse for py3.12: wheels staged from PyPI on the login node
pip install -q --no-index --find-links /scratch/paa40/glue_thesis_exp/redundancy/wheels igraph leidenalg
pip install -q --no-index --no-deps -e "$REPO"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
export NUMBA_THREADING_LAYER=workqueue
export NUMBA_CACHE_DIR="$SLURM_TMPDIR/numba" PYTHONNOUSERSITE=1
cd "$REPO"
pip freeze --local > "$SLURM_TMPDIR/pip_freeze.txt"
