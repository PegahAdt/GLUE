#!/bin/bash
# Build the wheelhouse venv. Usage: build_venv.sh <venv_dir>   (jobs: $SLURM_TMPDIR/env)
set -euo pipefail
module load StdEnv/2023 python/3.11 scipy-stack/2024b bedtools/2.31.0 igraph/0.10.13 >/dev/null 2>&1
export PYTHONNOUSERSITE=1
here="$(cd "$(dirname "$0")" && pwd)"
virtualenv --no-download -q "$1"
source "$1/bin/activate"
pip install --no-index -q --upgrade pip
pip install --no-index -q -r "$here/requirements.txt"
pip install --no-index -q --no-deps -e "$here/../.."
