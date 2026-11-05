#!/usr/bin/env python3
"""Save validation predictions of the provided baselines to predictions/*.npy.

This gives the analysis pipeline something to run on before the group's own
models exist, and shows the file convention every teammate should follow:

    predictions/<model_name>_val.npy   float array, shape [428, 12, 207]

Run:  python evaluation/save_baseline_predictions.py
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from starter_code.load_data import load_split  # noqa: E402
from baselines.baseline_1_linear_regression import fit_per_sensor_models, predict_per_sensor  # noqa: E402
from baselines.baseline_2_historical_average import build_lookup_table, predict_from_table  # noqa: E402

out = ROOT / "predictions"
out.mkdir(exist_ok=True)

train, val = load_split("train"), load_split("validation")

persistence = np.repeat(val["X"][:, -1:, :], val["Y"].shape[1], axis=1)
np.save(out / "persistence_val.npy", np.nan_to_num(persistence))

models = fit_per_sensor_models(train["X"], train["Y"], train["valid_mask"])
np.save(out / "linear_regression_val.npy", predict_per_sensor(models, val["X"]))

table, fallback = build_lookup_table(train)
np.save(out / "historical_average_val.npy", predict_from_table(val["timestamps"], table, fallback))

print("Saved:", *sorted(p.name for p in out.glob("*_val.npy")), sep="\n  ")
