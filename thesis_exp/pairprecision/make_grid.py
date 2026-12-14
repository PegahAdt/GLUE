"""Write one JSON config per run plus array manifests (configs/). Run from anywhere."""
import json
from pathlib import Path

import pandas as pd

from .pairing import ARMS_S1, ARMS_S2
from .run import run_id

HERE = Path(__file__).resolve().parent
CONF = HERE / "configs"
SEEDS = [0, 1, 2]


def write(name, cfgs):
    rows = []
    for c in cfgs:
        rid = run_id(c)
        path = CONF / f"{rid}.json"
        path.write_text(json.dumps(c, indent=1, sort_keys=True) + "\n")
        rows.append(dict(run_id=rid, config=path.name))
    pd.DataFrame(rows).to_csv(CONF / f"manifest_{name}.csv", index=False)
    return len(rows)


def main():
    CONF.mkdir(exist_ok=True)
    base = dict(smoke=False, smoke_n=None, max_epochs=None, lam_cross=None)
    smoke = dict(smoke=True, smoke_n=2000, max_epochs=3, lam_cross=None)
    n = {}
    # Smoke: one seed, every arm of both settings (U first; run sequentially in one job).
    n["smoke"] = write("smoke", [dict(smoke, setting=s, arm=a, seed=0)
                                 for s, arms in (("S1", ARMS_S1), ("S2", ARMS_S2)) for a in arms])
    for s, arms in (("S1", ARMS_S1), ("S2", ARMS_S2)):
        n[f"{s}_U"] = write(f"{s}_U", [dict(base, setting=s, arm="U", seed=k) for k in SEEDS])
        n[f"{s}_P"] = write(f"{s}_P", [dict(base, setting=s, arm=a, seed=k) for a in arms if a != "U" for k in SEEDS])
    # Optional sensitivity (not launched by default)
    n["S1_lam"] = write("S1_lam", [dict(base, setting="S1", arm=a, seed=k, lam_cross=0.1)
                                   for a in ("P-exact", "P-leiden-1") for k in SEEDS])
    print(n)


if __name__ == "__main__":
    main()
