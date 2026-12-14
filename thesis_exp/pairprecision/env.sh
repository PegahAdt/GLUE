# Source this file. Loads modules; activates $PP_VENV (default: the scratch venv,
# or $SLURM_TMPDIR/env inside jobs once build_venv.sh has run).
module load StdEnv/2023 python/3.11 scipy-stack/2024b bedtools/2.31.0 igraph/0.10.13 >/dev/null 2>&1
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export PP_BASE=/scratch/$USER/glue_thesis_exp/pairprecision
export PP_REPO=$PP_BASE/repo PP_OUT=$PP_BASE/outputs
if [[ -n ${SLURM_TMPDIR:-} && -d $SLURM_TMPDIR/env ]]; then PP_VENV=$SLURM_TMPDIR/env; else PP_VENV=${PP_VENV:-$PP_BASE/venv}; fi
source "$PP_VENV/bin/activate"
export PYTHONPATH="$PP_REPO${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1} OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1} NUMBA_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
# numba's omp layer segfaults inside LAPACK SVD under StdEnv/2023 FlexiBLAS (found by the edgecontrib agent)
export NUMBA_THREADING_LAYER=workqueue
export NUMBA_CACHE_DIR="${SLURM_TMPDIR:-/tmp}/numba_pp_${SLURM_JOB_ID:-local}"
