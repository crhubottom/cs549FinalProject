#!/usr/bin/env python3
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from starter_code.load_data import load_split  # noqa: E402
from starter_code.evaluate_validation import evaluate_predictions  # noqa: E402
from starter_code.create_submission import build_submission  # noqa: E402


def predict_persistence(X: np.ndarray,forecast_horizon: int) -> np.ndarray:
    """
    Last-value persistence baseline: predicts that each sensor's future values will be equal to its most recent observed value.
    X shape: [num_samples, input_window, num_sensors]
    Output shape: [num_samples, forecast_horizon, num_sensors]
    """

    num_samples, _, num_sensors = X.shape

    # Get the last observed value for each sample and sensor
    last_values = X[:, -1, :]

    # Handle NaN values by replacing them with 0.0
    last_values = np.nan_to_num(last_values, nan=0.0)

    # Repeat the last value across the entire forecast horizon
    predictions = np.repeat(last_values[:, np.newaxis, :],forecast_horizon,axis=1)

    return predictions.astype(np.float32)


def main() -> None:
    print("Persistence Baseline\n")

    train = load_split("train")
    forecast_horizon = train["Y"].shape[1]

    val = load_split("validation")

    print("Validation performance:")
    val_pred = predict_persistence(val["X"],forecast_horizon)

    evaluate_predictions(val_pred)

    test = load_split("test_features")

    test_pred = predict_persistence(test["X"],forecast_horizon)

    build_submission(test_pred,out_path="persistence_submission.csv")

    print("\nSubmission saved to persistence_submission.csv")


if __name__ == "__main__":
    main()