# Source this to get the heldout experiment environment (Fir, StdEnv/2023).
module load python/3.11.5 scipy-stack/2026a bedtools/2.31.0 igraph/0.10.16
source /scratch/$USER/glue_thesis_exp/heldout/venv/bin/activate
export HELDOUT_OUT=/scratch/$USER/glue_thesis_exp/heldout/outputs
export PYTHONNOUSERSITE=1
