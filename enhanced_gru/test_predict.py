
"""Automated tests for the GRU prediction pipeline."""

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from enhanced_gru.predict import (
    load_checkpoint,
    create_prediction_loader,
    predict_mph,
    compute_horizon_mae,
)

from enhanced_gru.preprocessing import TrafficScaler
from starter_code.load_data import load_split
from starter_code.evaluate_validation import evaluate_predictions


SMOKE_DIR = Path(
    "enhanced_gru/results/enhanced_seed42_smoke"
)

CHECKPOINT = SMOKE_DIR / "best_model.pt"

DEVICE = torch.device("cpu")


def test_checkpoint_restoration():
    """Verify model and scaler restoration."""

    model, scaler, checkpoint = load_checkpoint(
        CHECKPOINT,
        DEVICE,
    )

    assert model.count_parameters() == 552372
    assert model.training is False

    assert checkpoint["epoch"] == 2

    assert scaler.mode == "global"

    assert np.isclose(
        scaler.mean,
        58.585,
        atol=1e-3,
    )

    assert np.isclose(
        scaler.std,
        12.811,
        atol=1e-3,
    )

    assert checkpoint["experiment_config"]["experiment"] == "enhanced"

    print("PASS: Checkpoint and scaler restoration")


def test_prediction_clipping():
    """Verify clipping and inverse normalization."""

    scaler = TrafficScaler("global")

    scaler.mean = np.asarray(
        50.0,
        dtype=np.float32,
    )

    scaler.std = np.asarray(
        10.0,
        dtype=np.float32,
    )

    model = torch.nn.Identity()

    X = torch.tensor(
        [[[-6.0, 0.0, 3.0]]],
        dtype=torch.float32,
    )

    loader = DataLoader(
        TensorDataset(X),
        batch_size=1,
        shuffle=False,
    )

    unclipped = predict_mph(
        model,
        loader,
        scaler,
        DEVICE,
        clip=False,
    )

    clipped = predict_mph(
        model,
        loader,
        scaler,
        DEVICE,
        clip=True,
    )

    expected_unclipped = np.array(
        [[[-10.0, 50.0, 80.0]]],
        dtype=np.float32,
    )

    expected_clipped = np.array(
        [[[0.0, 50.0, 70.0]]],
        dtype=np.float32,
    )

    np.testing.assert_allclose(
        unclipped,
        expected_unclipped,
    )

    np.testing.assert_allclose(
        clipped,
        expected_clipped,
    )

    print("PASS: Inverse normalization and clipping")


def test_horizon_mae():
    """Verify masked MAE for individual horizons."""

    predictions = np.array(
        [
            [[10.0, 20.0], [30.0, 40.0]],
            [[50.0, 60.0], [70.0, 80.0]],
        ],
        dtype=np.float32,
    )

    targets = np.array(
        [
            [[12.0, np.nan], [34.0, np.nan]],
            [[56.0, 68.0], [80.0, 92.0]],
        ],
        dtype=np.float32,
    )

    valid_mask = np.array(
        [
            [True, False],
            [True, True],
        ],
        dtype=bool,
    )

    results = compute_horizon_mae(
        predictions,
        targets,
        valid_mask,
    )

    expected_h01 = (2.0 + 6.0 + 8.0) / 3

    expected_h02 = (4.0 + 10.0 + 12.0) / 3

    assert np.isclose(
        results["h01"],
        expected_h01,
    )

    assert np.isclose(
        results["h02"],
        expected_h02,
    )

    print("PASS: Masked horizon-level MAE")


def test_invalid_prediction_handling():
    """Ensure non-finite predictions are rejected."""

    scaler = TrafficScaler("global")

    scaler.mean = np.asarray(
        50.0,
        dtype=np.float32,
    )

    scaler.std = np.asarray(
        10.0,
        dtype=np.float32,
    )

    model = torch.nn.Identity()

    for value in [float("nan"), float("inf")]:

        X = torch.tensor(
            [[[value]]],
            dtype=torch.float32,
        )

        loader = DataLoader(
            TensorDataset(X),
            batch_size=1,
        )

        try:
            predict_mph(
                model,
                loader,
                scaler,
                DEVICE,
            )

        except ValueError as error:

            assert "NaN or infinite" in str(error)

        else:
            raise AssertionError(
                "Non-finite predictions were accepted."
            )

    print("PASS: Non-finite predictions rejected")


def test_empty_mask():
    """Ensure invalid horizon evaluations are rejected."""

    predictions = np.zeros(
        (2, 12, 207),
        dtype=np.float32,
    )

    targets = np.zeros_like(predictions)

    mask = np.zeros(
        (2, 207),
        dtype=bool,
    )

    try:
        compute_horizon_mae(
            predictions,
            targets,
            mask,
        )

    except ValueError as error:

        assert "No valid targets" in str(error)

    else:
        raise AssertionError(
            "An empty validity mask was accepted."
        )

    print("PASS: Empty validity mask rejected")


def test_validation_predictions():
    """Verify full validation inference and sample order."""

    model, scaler, checkpoint = load_checkpoint(
        CHECKPOINT,
        DEVICE,
    )

    loader = create_prediction_loader(
        "validation",
        scaler,
        checkpoint["experiment_config"],
        batch_size=64,
    )

    raw = load_split("validation")

    np.testing.assert_array_equal(
        loader.dataset.sample_ids,
        raw["sample_id"],
    )

    np.testing.assert_array_equal(
        loader.dataset.sensor_ids,
        raw["sensor_ids"],
    )

    predictions = predict_mph(
        model,
        loader,
        scaler,
        DEVICE,
    )

    assert predictions.shape == (428, 12, 207)

    assert predictions.dtype == np.float32

    assert np.isfinite(predictions).all()

    assert predictions.min() >= 0.0

    assert predictions.max() <= 70.0

    print("PASS: Validation prediction shape and range")

    print("PASS: Validation sample and sensor ordering")

    return predictions, raw


def test_official_metric_consistency(predictions, raw):
    """Compare horizon MAE against the official evaluator."""

    metrics = evaluate_predictions(predictions)

    horizon_mae = compute_horizon_mae(
        predictions,
        raw["Y"],
        raw["valid_mask"],
    )

    assert len(horizon_mae) == 12

    mean_horizon_mae = np.mean(
        list(horizon_mae.values())
    )

    assert np.isclose(
        mean_horizon_mae,
        metrics["MAE"],
        atol=1e-5,
    )

    print("PASS: Official and horizon MAE consistency")


def test_saved_artifacts(predictions):
    """Verify saved prediction and metrics files."""

    prediction_path = (
        SMOKE_DIR / "validation_predictions.npy"
    )

    metrics_path = (
        SMOKE_DIR / "validation_metrics.json"
    )

    assert prediction_path.is_file()

    assert metrics_path.is_file()

    saved_predictions = np.load(
        prediction_path,
        allow_pickle=False,
    )

    np.testing.assert_allclose(
        saved_predictions,
        predictions,
        rtol=1e-5,
        atol=1e-5,
    )

    with metrics_path.open(
        encoding="utf-8"
    ) as file:

        metrics = json.load(file)

    assert metrics["smoke_test"] is True

    assert metrics["prediction_shape"] == [
        428, 12, 207
    ]

    assert len(metrics["horizon_mae"]) == 12

    assert np.isclose(
        metrics["official_clipped_metrics"]["MAE"],
        np.mean(list(metrics["horizon_mae"].values())),
        atol=1e-5,
    )

    print("PASS: Saved prediction and metrics consistency")


def test_test_split_predictions():
    """Verify ordered inference on the unlabeled test split."""

    model, scaler, checkpoint = load_checkpoint(
        CHECKPOINT,
        DEVICE,
    )

    loader = create_prediction_loader(
        "test_features",
        scaler,
        checkpoint["experiment_config"],
        batch_size=64,
    )

    raw = load_split("test_features")

    assert loader.dataset.has_targets is False

    np.testing.assert_array_equal(
        loader.dataset.sample_ids,
        raw["sample_id"],
    )

    np.testing.assert_array_equal(
        loader.dataset.sensor_ids,
        raw["sensor_ids"],
    )

    predictions = predict_mph(
        model,
        loader,
        scaler,
        DEVICE,
    )

    assert predictions.shape == (713, 12, 207)

    assert predictions.dtype == np.float32

    assert np.isfinite(predictions).all()

    assert predictions.min() >= 0.0

    assert predictions.max() <= 70.0

    print("PASS: Test prediction shape and range")

    print("PASS: Test sample and sensor ordering")

    print("PASS: Unlabeled test inference")


def main():

    torch.set_num_threads(4)

    print("Testing GRU prediction pipeline...\n")

    test_checkpoint_restoration()

    test_prediction_clipping()

    test_horizon_mae()

    test_invalid_prediction_handling()

    test_empty_mask()

    predictions, raw = test_validation_predictions()

    test_official_metric_consistency(
        predictions,
        raw,
    )

    test_saved_artifacts(predictions)

    test_test_split_predictions()

    print("\nAll prediction pipeline tests passed.")


if __name__ == "__main__":
    main()
