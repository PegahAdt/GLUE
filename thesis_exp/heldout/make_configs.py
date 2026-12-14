"""Write one JSON config per run plus a list file for a Slurm array.

  python make_configs.py main    --seeds 0 1 2            -> configs/main/*.json,  configs/main.txt   (18 runs)
  python make_configs.py corrupt --seeds 0                -> configs/corrupt/*.json, configs/corrupt.txt (6 runs)
  python make_configs.py smoke                            -> configs/smoke/*.json, configs/smoke.txt (12 runs)
"""
import argparse
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import common  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("grid", choices=["main", "corrupt", "smoke"])
ap.add_argument("--seeds", type=int, nargs="+", default=[0])
a = ap.parse_args()
cdir = common.HERE / "configs" / a.grid
cdir.mkdir(parents=True, exist_ok=True)
corrupt = {"graph": str(common.OUT / "step4" / "corrupt.graphml.gz"),
           "pairs_csv": str(common.HERE / "data" / "pairs_pbmc_corrupt.csv")}
jobs = []
variants = [("pbmc", {})] if a.grid == "main" else [("pbmcC", corrupt)] if a.grid == "corrupt" else \
    [("pbmc", {}), ("pbmcC", corrupt)]
out_root = str(common.OUT / ("runs_smoke" if a.grid == "smoke" else "runs"))
for prefix, extra in variants:
    for s in a.seeds:
        for fold in [None, 0, 1, 2, 3, 4]:
            name = f"{prefix}_{'full' if fold is None else f'fold{fold}'}_seed{s}"
            cfg = {"run_name": name, "fold": fold, "seed": s, "out_root": out_root, **extra}
            if a.grid == "smoke":
                cfg.update(max_epochs=3, max_train_cells=2000)
            p = cdir / f"{name}.json"
            p.write_text(json.dumps(cfg, indent=1) + "\n")
            jobs.append(str(p))
(common.HERE / "configs" / f"{a.grid}.txt").write_text("\n".join(jobs) + "\n")
print(len(jobs), "configs ->", common.HERE / "configs" / f"{a.grid}.txt")
