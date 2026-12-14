#!/bin/bash
# Run one or more ablation2x2 configs sequentially inside an existing Slurm allocation.
# Skips configs whose receipt.json already says "completed".
set -uo pipefail
source /scratch/paa40/glue_thesis_exp/ablation2x2/repo/thesis_exp/ablation2x2/slurm/job_env.sh
rc=0
for cfg in "$@"; do
  outdir=$(python -c "import json,sys;print(json.load(open(sys.argv[1]))['output_dir'])" "$cfg")
  if [[ -f "$outdir/receipt.json" ]] && grep -q '"status": "completed"' "$outdir/receipt.json"; then
    echo "SKIP completed $cfg"; continue
  fi
  echo "=== $(date -Is) START $cfg"
  mkdir -p "$outdir"
  if python -u "$REPO/thesis_exp/ablation2x2/train.py" "$cfg" > "$outdir/train.log" 2>&1; then
    echo "=== $(date -Is) OK $cfg"
  else
    echo "=== $(date -Is) FAIL $cfg (see $outdir/train.log)"; tail -20 "$outdir/train.log"; rc=1
  fi
done
exit $rc
