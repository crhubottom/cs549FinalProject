#!/usr/bin/env python3

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import xgboost as xgb
from sklearn.multioutput import MultiOutputRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from starter_code.load_data import load_split  # noqa: E402
from starter_code.evaluate_validation import evaluate_predictions  # noqa: E402
from starter_code.create_submission import build_submission  # noqa: E402


def fit_per_sensor_models(X_train: np.ndarray, Y_train: np.ndarray, valid_mask: np.ndarray) -> list[MultiOutputRegressor]:
    """X_train, Y_train: [num_samples, 12, num_sensors]. Returns one fitted model per sensor.

    Rows where `valid_mask[:, s]` is False overlapped a long missing-data gap
    for that sensor (X/Y contain NaN there) and are excluded from that
    sensor's training set.
    """
    X_train_safe = np.nan_to_num(X_train, nan=0.0)
    Y_train_safe = np.nan_to_num(Y_train, nan=0.0)
    start_time = time.time()  # added to give feedback on how long each sensor takes to train


    num_sensors = X_train.shape[2]
    models = []
    for s in range(num_sensors):
        rows = valid_mask[:, s]
        print(f"Training sensor {s + 1}/{num_sensors} "f"({rows.sum()} samples)...", flush=True)
        model = MultiOutputRegressor(xgb.XGBRegressor(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="reg:squarederror",
            eval_metric="rmse",
            tree_method="hist",
            random_state=42,
            n_jobs=-1
        ))
        model.fit(X_train_safe[rows, :, s], Y_train_safe[rows, :, s])
        print(f"Finished sensor {s + 1} in "f"{time.time() - start_time:.2f} seconds",flush=True)
        models.append(model)
    return models


def predict_per_sensor(models: list[MultiOutputRegressor], X: np.ndarray) -> np.ndarray:
    """Predicts for every row.

    Rows whose input overlapped a long gap are filled with 0.0 purely so
    `.predict()` (which rejects NaN) doesn't raise; those specific
    predictions are never used, since sample_submission.csv never asks for
    an excluded (sample, sensor) pair.
    """
    num_samples, _, num_sensors = X.shape
    forecast_horizon = 12
    preds = np.empty((num_samples, forecast_horizon, num_sensors), dtype=np.float32)
    X_safe = np.nan_to_num(X, nan=0.0)
    for s, model in enumerate(models):
        preds[:, :, s] = model.predict(X_safe[:, :, s])
    return preds


def main() -> None:
    print("Baseline 3: Per-sensor XGBoost\n")

    train = load_split("train")
    models = fit_per_sensor_models(train["X"], train["Y"], train["valid_mask"])
    print(f"Fitted {len(models)} independent XGBoost models (one per sensor).")

    val = load_split("validation")
    val_pred = predict_per_sensor(models, val["X"])
    print("\nValidation performance:")
    evaluate_predictions(val_pred)

    # save validation predictions for evaluation/run_comparison.py
    pred_dir = Path(__file__).resolve().parent.parent / "predictions"
    pred_dir.mkdir(exist_ok=True)
    np.save(pred_dir / "xgboost_val.npy", val_pred)

    test = load_split("test_features")
    test_pred = predict_per_sensor(models, test["X"])
    # own filename, so it no longer overwrites the linear-regression baseline's submission
    build_submission(test_pred, out_path="baseline_3_xgboost_submission.csv")


if __name__ == "__main__":
    main()
