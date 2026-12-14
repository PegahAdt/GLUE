r"""
Step 2: train the GCN-GLUE checkpoint (upstream master code path, default
hyperparameters via ``scglue.models.fit_SCGLUE``) on SHARE-seq training cells,
unpaired, no labels.

Usage: python -m thesis_exp.redundancy.train_checkpoint --config CFG
"""

import argparse
import inspect
import json
import re
from pathlib import Path

import pandas as pd

import scglue

from . import core
from .canonical import fit_canonical
from .evaluate import evaluate


def parse_log(path: Path) -> dict:
    text = path.read_text() if path.exists() else ""
    info = {}
    for phase, chunk in zip(("pretrain", "finetune"), re.split(r'Using training directory: "[^"]*fine-tune"', text, maxsplit=1)):
        epochs = [int(m) for m in re.findall(r"\[Epoch (\d+)\]", chunk)]
        restored = re.findall(r'Restoring checkpoint "(\d+)"', chunk)
        info[phase] = dict(epochs_run=max(epochs) if epochs else 0,
                           early_stopping_epoch=int(restored[-1]) if restored else None)
        vals = re.findall(r"\[Epoch \d+\] train=.*?, val=(\{.*?\}), [\d.]+s elapsed", chunk)
        info[phase]["last_val_losses"] = vals[-1] if vals else None
    return info


def _save_bw(adatas, path: Path) -> None:
    bw = pd.concat([pd.DataFrame(dict(modality=k, obs_name=a.obs_names,
                                      balancing_weight=a.obs["balancing_weight"].to_numpy()))
                    for k, a in adatas.items()])
    bw.to_csv(path, index=False)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    a = p.parse_args()
    cfg = core.load_config(a.config)
    tr = cfg["train"]
    out = Path(cfg["out_root"]) / cfg["run_name"]
    out.mkdir(parents=True, exist_ok=True)
    start = core.now()
    core.save_resolved_config(cfg, out)
    scglue.log.log_file = str(out / "scglue.log")
    scglue.config.PRINT_LOSS_INTERVAL = 1  # log every epoch (logging only)

    adatas = core.load_adatas(cfg, partition="train", limit=tr.get("limit_cells"))
    graph = core.load_graph(cfg)
    found = core.verify_inputs(cfg, adatas, graph)
    core.configure(adatas)
    fit_overrides = {"max_epochs": tr["max_epochs"]} if tr.get("max_epochs") else None  # smoke only
    ckpt = out / "final.dill"
    bw_path = out / "balancing_weights.csv.gz"
    if ckpt.exists() and bw_path.exists():  # resume: evaluation / receipt only
        model = scglue.models.load_model(ckpt)
        print(f"Resuming from existing {ckpt}", flush=True)
    else:
        model, resolved = fit_canonical(adatas, graph, cfg["seed"], out / "fit",
                                        init_overrides=tr.get("init_overrides"),
                                        fit_overrides=fit_overrides)
        (out / "resolved_args.json").write_text(json.dumps(resolved, indent=2, default=str))
        model.save(ckpt)
        _save_bw(adatas, bw_path)
    metrics = evaluate(model, cfg)
    (out / "validation_metrics.json").write_text(json.dumps(metrics, indent=2, default=float))
    g2v = model.net.g2v
    core.write_receipt(
        out, cfg, start,
        n_train_cells={k: a.n_obs for k, a in adatas.items()},
        inputs=found, split_sha256=core.sha256_file(core.REPO / cfg["split_file"]),
        model_init_defaults={k: v.default for k, v in inspect.signature(
            scglue.models.SCGLUEModel.__init__).parameters.items()
            if k in ("latent_dim", "h_depth", "h_dim", "dropout", "shared_batches")},
        latent_dim_used=int(g2v.vrepr.shape[1]),
        training_log=parse_log(out / "scglue.log"),
        validation_metrics=metrics,
        artifacts=dict(checkpoint=str(ckpt), checkpoint_sha256=core.sha256_file(ckpt),
                       log=str(out / "scglue.log")),
    )
    print(json.dumps(metrics, indent=2, default=float))


if __name__ == "__main__":
    main()
