r"""
Noise-corrected size of the mean gate gradient (step 7, post hoc).

SNR grows with K and shrinks with per-draw noise, so it cannot say whether the
full-objective mean is *smaller* than the data-only mean. The unbiased estimate
of the mean square of the true means is  mean(m^2 - sd^2 / K).

Usage: python -m thesis_exp.redundancy.effect_size --root OUT_ROOT
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import core


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    root = Path(p.parse_args().root)
    out = []
    for run in sorted(root.glob("stationarity*seed0*")):
        K = json.loads((run / "receipt.json").read_text())["K"]
        t = pd.read_parquet(run / "tension_score.parquet")
        se2_d = (t["mean"] / t["SNR"]) ** 2           # (sd / sqrt(K))^2
        se2_f = (t["full_mean"] / t["full_SNR"]) ** 2
        ms_d, ms_f = (t["mean"] ** 2 - se2_d).mean(), (t["full_mean"] ** 2 - se2_f).mean()
        out.append(dict(run=run.name, K=K,
                        rms_true_mean_data_only=np.sqrt(max(ms_d, 0)), rms_true_mean_full=np.sqrt(max(ms_f, 0)),
                        ratio_full_over_data=np.sqrt(max(ms_f, 0) / ms_d),
                        rms_se_data_only=np.sqrt(se2_d.mean()), rms_se_full=np.sqrt(se2_f.mean()),
                        corr_means=np.corrcoef(t["mean"], t["full_mean"])[0, 1]))
    df = pd.DataFrame(out)
    (core.HERE / "results").mkdir(exist_ok=True)
    df.to_csv(core.HERE / "results" / "gate_gradient_effect_size.csv", index=False)
    print(df.to_string())


if __name__ == "__main__":
    main()
