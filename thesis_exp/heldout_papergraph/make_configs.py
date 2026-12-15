"""python make_configs.py -> configs/{main,decoy,smoke}.txt plus one JSON per run (consumed by ../heldout/train.py)."""
import json

from build_graph import HERE, PG_OUT

G = PG_OUT / "graph"
V = {"main": ("pg", "dist.graphml.gz", "pairs.csv.gz", range(4)), "decoy": ("pgD", "decoy.graphml.gz", "pairs_decoy.csv.gz", range(3))}
for grid, (prefix, graph, pairs, seeds) in V.items():
    d = HERE / "configs" / grid
    d.mkdir(parents=True, exist_ok=True)
    L = []
    for s in seeds:
        for f in [None, 0, 1, 2, 3, 4]:
            n = f"{prefix}_{'full' if f is None else f'fold{f}'}_seed{s}"
            c = {"run_name": n, "fold": f, "seed": s, "out_root": str(PG_OUT / "runs"), "graph": str(G / graph), "pairs_csv": str(G / pairs)}
            (d / f"{n}.json").write_text(json.dumps(c, indent=1) + "\n")
            L.append(str(d / f"{n}.json"))
    (HERE / "configs" / f"{grid}.txt").write_text("\n".join(L) + "\n")
d = HERE / "configs" / "smoke"
d.mkdir(exist_ok=True)
L = []
for n in ("main/pg_full_seed0", "decoy/pgD_fold0_seed0"):  # all cells, 5 epochs per stage: gives time per epoch
    c = json.loads((HERE / "configs" / f"{n}.json").read_text())
    c.update(out_root=str(PG_OUT / "runs_smoke"), max_epochs=5)
    p = d / f"{c['run_name']}.json"
    p.write_text(json.dumps(c, indent=1) + "\n")
    L.append(str(p))
(HERE / "configs" / "smoke.txt").write_text("\n".join(L) + "\n")
