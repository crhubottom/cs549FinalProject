#!/usr/bin/env python3
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from starter_code.load_data import load_split  # noqa: E402
from starter_code.evaluate_validation import evaluate_predictions  # noqa: E402
from starter_code.create_submission import build_submission  # noqa: E402



def fit_per_sensor_models(X_train: np.ndarray,Y_train: np.ndarray,valid_mask: np.ndarray) -> list[RandomForestRegressor]:

    num_sensors = X_train.shape[2]
    models = []

    for s in range(num_sensors):
        start_time = time.time() #added to give feedback on how long each sensor takes to train

        rows = valid_mask[:, s] #mask for valid rows for this sensor

        print(f"Training sensor {s + 1}/{num_sensors} "f"({rows.sum()} samples)...",flush=True)

        #using a random forest regressor for each sensor, with 100 trees, a max depth of 15, and using all available cores for parallel processing
        model = RandomForestRegressor(n_estimators=100,random_state=42,n_jobs=-1,max_depth=15)

        #fit the model on the valid rows for this sensor
        model.fit(X_train[rows, :, s],Y_train[rows, :, s])

        print(f"Finished sensor {s + 1} in "f"{time.time() - start_time:.2f} seconds",flush=True)
        models.append(model)

    return models



def predict_per_sensor(models: list[RandomForestRegressor],X: np.ndarray,forecast_horizon: int) -> np.ndarray:
    num_samples, _, num_sensors = X.shape

    preds = np.empty((num_samples, forecast_horizon, num_sensors),dtype=np.float32)

    X_safe = np.nan_to_num(X, nan=0.0)

    for s, model in enumerate(models):
        preds[:, :, s] = model.predict(X_safe[:, :, s])

    return preds


def main() -> None:
    print("Baseline: Per-sensor Random Forest\n")


    train = load_split("train")
    models = fit_per_sensor_models(train["X"], train["Y"], train["valid_mask"])
    print(f"Fitted {len(models)} independent random forest models (one per sensor).")





    #how far in the future we want to predict, given by size of Y
    forecast_horizon = train["Y"].shape[1]
    val = load_split("validation")
    print("\nValidation performance:")
    val_pred = predict_per_sensor(models, val["X"], forecast_horizon)
    evaluate_predictions(val_pred)

    # save validation predictions for evaluation/run_comparison.py
    pred_dir = Path(__file__).resolve().parent.parent / "predictions"
    pred_dir.mkdir(exist_ok=True)
    np.save(pred_dir / "random_forest_val.npy", val_pred)

    test = load_split("test_features")
    test_pred = predict_per_sensor(models, test["X"], forecast_horizon)

    # own filename, so it no longer overwrites the linear-regression baseline's submission
    build_submission(test_pred, out_path="baseline_random_forest_submission.csv")


if __name__ == "__main__":
    main()
