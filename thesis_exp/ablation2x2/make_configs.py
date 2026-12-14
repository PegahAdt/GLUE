#!/usr/bin/env python
r"""Write one JSON config per run, plus array manifests, for ablation2x2."""
import json
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
OUT = pathlib.Path("/scratch/paa40/glue_thesis_exp/ablation2x2/outputs")

CONDITIONS = {  # id: (message_passing, graph_nll_weight, graph)
    "C1": (True, 1.0, "original"),
    "C2": (False, 1.0, "original"),
    "C3": (True, 0.0, "original"),
    "C4": (False, 0.0, "original"),
    "C5": (True, 1.0, "rewired"),
    "C6": (False, 1.0, "rewired"),
}
GRAPH_FILE = {"original": "graph_original.graphml.gz", "rewired": "graph_rewired_seed0.graphml.gz"}
GRID = {
    "shareseq": dict(conditions=list(CONDITIONS), settings=["S1", "S2"]),
    "pbmc": dict(conditions=["C1", "C2", "C3", "C4"], settings=["S1"]),
}
SEEDS = [0, 1, 2]
HYPERPARAMETERS = (  # recorded for provenance; all are upstream defaults (not passed explicitly)
    "SCGLUEModel(latent_dim=50, h_depth=2, h_dim=256, dropout=0.2, disc_norm=False); "
    "compile(lam_data=1, lam_kl=1, lam_graph=0.02, lam_align=0.05, lam_sup=0.02, dsc_steps=1, lr=2e-3, RMSprop); "
    "fit(neg_samples=10, val_split=0.1, data_batch_size=128, graph_batch_size/max_epochs/patience/"
    "reduce_lr_patience=AUTO); run_GLUE.py two-stage: pretrain(align_burnin=inf, safe_burnin=False) -> "
    "estimate_balancing_weight(resolution=1, cutoff=0.5, power=4) -> new model + adopt_pretrained_model -> "
    "fine-tune(same fit args, same seed); "
    "configure_dataset prob_model=NB, use_rep X_pca/X_lsi (100 dims)"
)


def config(dataset, setting, cond, seed, smoke=None):
    mp, w, g = CONDITIONS[cond]
    tag = "smoke_" if smoke else ""
    run_id = f"{tag}{dataset}_{setting}_{cond}_seed{seed}"
    return dict(
        run_id=run_id, dataset=dataset, setting=setting, condition=cond, seed=seed,
        message_passing=mp, graph_nll_weight=w, graph=g, graph_file=GRAPH_FILE[g],
        inputs_dir=str(OUT / "inputs" / dataset),
        # canonical run_GLUE.py procedure (2026-12-14); earlier fit_SCGLUE outputs live in runs/ and smoke/
        output_dir=str(OUT / ("smoke_canonical" if smoke else "canonical") / run_id),
        smoke=smoke, hyperparameters=HYPERPARAMETERS,
    )


def write(cfgs, manifest):
    cdir = HERE / "configs"
    cdir.mkdir(exist_ok=True)
    paths = []
    for c in cfgs:
        p = cdir / f"{c['run_id']}.json"
        p.write_text(json.dumps(c, indent=2, sort_keys=True) + "\n")
        paths.append(str(p))
    (HERE / manifest).write_text("\n".join(paths) + "\n")
    return paths


def main():
    smoke = dict(max_epochs=3, max_train_cells=2000)
    write([config("shareseq", s, c, 0, smoke) for s in ("S1", "S2") for c in CONDITIONS]
          + [config("pbmc", "S1", c, 0, smoke) for c in ("C1", "C2", "C3", "C4")],
          "manifest_smoke.txt")
    for ds, g in GRID.items():
        cfgs = [config(ds, s, c, seed) for s in g["settings"] for c in g["conditions"] for seed in SEEDS]
        print(ds, len(write(cfgs, f"manifest_{ds}.txt")))


if __name__ == "__main__":
    main()
