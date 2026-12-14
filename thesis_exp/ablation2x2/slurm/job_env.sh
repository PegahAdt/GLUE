#!/bin/bash
# Source inside a Slurm job: fresh venv in $SLURM_TMPDIR from the pinned wheelhouse requirements.
set -euo pipefail
REPO=/scratch/paa40/glue_thesis_exp/ablation2x2/repo
# igraph/0.10.13 provides python-igraph 0.11.8, needed by leidenalg (balancing-weight Leiden clustering)
module load StdEnv/2023 gcc/12.3 python/3.11.5 bedtools/2.31.0 igraph/0.10.13
virtualenv --no-download -q "$SLURM_TMPDIR/env"
source "$SLURM_TMPDIR/env/bin/activate"
pip install --no-index -q --upgrade pip
pip install --no-index -q -r "$REPO/thesis_exp/ablation2x2/requirements.txt"
pip install --no-index --no-deps -q -e "$REPO"
export NUMBA_THREADING_LAYER=workqueue  # numba omp layer segfaults in LAPACK SVD on StdEnv/2023
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1} PYTHONNOUSERSITE=1
python -c "import scglue,pathlib,sys; f=pathlib.Path(scglue.__file__).resolve(); assert str(f).startswith('$REPO/'), f; print('scglue', f)"
