
"""Automated tests for the GRU training pipeline."""

import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from enhanced_gru.train import (
    set_seed,
    resolve_device,
    get_temporal_configuration,
    train_one_epoch,
    evaluate,
)

from enhanced_gru.model import TrafficGRU
from enhanced_gru.preprocessing import TrafficScaler
from enhanced_gru.dataset import TrafficDataset


SMOKE_DIR = Path(
    "enhanced_gru/results/enhanced_seed42_smoke"
)


def test_experiment_configurations():
    """Verify all four experiment configurations."""

    expected = {
        "standard": (False, False),
        "tod": (True, False),
        "dow": (False, True),
        "enhanced": (True, True),
    }

    for name, flags in expected.items():
        assert get_temporal_configuration(name) == flags

    print("PASS: Experiment configurations")


def test_seed_reproducibility():
    """Verify random seed initialization."""

    set_seed(42)

    first_numpy = np.random.rand(5)
    first_torch = torch.randn(5)

    set_seed(42)

    second_numpy = np.random.rand(5)
    second_torch = torch.randn(5)

    assert np.array_equal(first_numpy, second_numpy)
    assert torch.equal(first_torch, second_torch)

    print("PASS: Random seed reproducibility")


def test_device_selection():
    """Verify CPU and automatic device selection."""

    assert resolve_device("cpu").type == "cpu"

    expected = (
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    assert resolve_device("auto").type == expected

    print("PASS: Device selection")


def test_weighted_validation_mae():
    """Verify MAE is weighted by valid target count."""

    model = torch.nn.Identity()

    X = torch.tensor([
        [[2., 2., 2.]],
        [[2., 2., 2.]],
        [[6., 6., 6.]],
    ])

    Y = torch.zeros_like(X)

    mask = torch.tensor([
        [True, True, True],
        [True, True, True],
        [True, False, False],
    ])

    loader = DataLoader(
        TensorDataset(X, Y, mask),
        batch_size=2,
        shuffle=False,
    )

    result = evaluate(
        model,
        loader,
        torch.device("cpu"),
        scale=1.0,
    )

    expected = (2.0 * 6 + 6.0) / 7

    assert np.isclose(result, expected)

    print(
        f"PASS: Weighted validation MAE "
        f"({result:.6f})"
    )


def test_training_parameter_updates():
    """Verify training changes model parameters."""

    model = TrafficGRU(
        input_size=5,
        hidden_size=16,
        num_layers=1,
        num_sensors=3,
        history_steps=4,
        forecast_steps=2,
    )

    X = torch.randn(8, 4, 5)
    Y = torch.randn(8, 2, 3)

    mask = torch.ones(
        (8, 3), dtype=torch.bool
    )

    loader = DataLoader(
        TensorDataset(X, Y, mask),
        batch_size=4,
    )

    optimizer = torch.optim.Adam(
        model.parameters(), lr=0.001
    )

    before = [
        p.detach().clone()
        for p in model.parameters()
    ]

    mae = train_one_epoch(
        model,
        loader,
        optimizer,
        torch.device("cpu"),
        scale=1.0,
    )

    assert np.isfinite(mae)

    assert any(
        not torch.equal(old, new.detach())
        for old, new in zip(
            before, model.parameters()
        )
    )

    print("PASS: Training parameter updates")


def test_invalid_batch_handling():
    """Verify completely invalid batches are skipped."""

    model = TrafficGRU(
        input_size=5,
        hidden_size=16,
        num_layers=1,
        num_sensors=3,
        history_steps=4,
        forecast_steps=2,
    )

    X = torch.randn(4, 4, 5)

    Y = torch.full(
        (4, 2, 3), float("nan")
    )

    mask = torch.zeros(
        (4, 3), dtype=torch.bool
    )

    loader = DataLoader(
        TensorDataset(X, Y, mask),
        batch_size=2,
    )

    optimizer = torch.optim.Adam(
        model.parameters(), lr=0.001
    )

    before = [
        p.detach().clone()
        for p in model.parameters()
    ]

    try:
        train_one_epoch(
            model,
            loader,
            optimizer,
            torch.device("cpu"),
            scale=1.0,
        )

    except RuntimeError as error:

        assert "No valid training targets" in str(error)

    else:
        raise AssertionError(
            "Expected RuntimeError."
        )

    assert all(
        torch.equal(old, new.detach())
        for old, new in zip(
            before, model.parameters()
        )
    )

    assert len(optimizer.state) == 0

    print("PASS: Completely invalid batches skipped")


def test_smoke_artifacts():
    """Verify generated experiment files."""

    required_files = [
        "best_model.pt",
        "config.json",
        "history.csv",
        "summary.json",
    ]

    for filename in required_files:
        assert (SMOKE_DIR / filename).is_file()

    print("PASS: Smoke-test artifacts")


def test_history_consistency():
    """Verify history and experiment summary agree."""

    with open(
        SMOKE_DIR / "summary.json",
        encoding="utf-8",
    ) as file:

        summary = json.load(file)

    with open(
        SMOKE_DIR / "history.csv",
        newline="",
        encoding="utf-8",
    ) as file:

        history = list(csv.DictReader(file))

    assert summary["smoke_test"] is True

    assert len(history) == summary["epochs_completed"]

    best_row = min(
        history,
        key=lambda row: float(row["validation_mae"]),
    )

    assert int(best_row["epoch"]) == summary["best_epoch"]

    assert np.isclose(
        float(best_row["validation_mae"]),
        summary["best_validation_mae"],
    )

    expected_improvement = (
        (
            summary["persistence_mae"]
            - summary["best_validation_mae"]
        )
        / summary["persistence_mae"]
        * 100
    )

    assert np.isclose(
        expected_improvement,
        summary["improvement_over_persistence_percent"],
    )

    print("PASS: History and summary consistency")


def test_checkpoint_restoration():
    """Restore the saved model and verify validation MAE."""

    checkpoint = torch.load(
        SMOKE_DIR / "best_model.pt",
        map_location="cpu",
        weights_only=True,
    )

    model = TrafficGRU(
        **checkpoint["model_config"]
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    scaler = TrafficScaler(
        checkpoint["scaler"]["mode"]
    )

    scaler.mean = (
        checkpoint["scaler"]["mean"].cpu().numpy()
    )

    scaler.std = (
        checkpoint["scaler"]["std"].cpu().numpy()
    )

    config = checkpoint["experiment_config"]

    validation = TrafficDataset(
        split="validation",
        scaler=scaler,
        use_time_of_day=config["use_time_of_day"],
        use_day_of_week=config["use_day_of_week"],
    )

    loader = DataLoader(
        validation,
        batch_size=config["batch_size"],
        shuffle=False,
    )

    restored_mae = evaluate(
        model,
        loader,
        torch.device("cpu"),
        scale=scaler.std,
    )

    saved_mae = checkpoint["validation_mae"]

    assert np.isclose(
        restored_mae,
        saved_mae,
        atol=1e-5,
        rtol=1e-5,
    )

    print("PASS: Checkpoint restoration")

    print(
        f"PASS: Restored validation MAE "
        f"({restored_mae:.4f} mph)"
    )


if __name__ == "__main__":

    torch.set_num_threads(4)
    set_seed(42)

    print("\nTesting GRU training pipeline...\n")

    test_experiment_configurations()
    test_seed_reproducibility()
    test_device_selection()
    test_weighted_validation_mae()
    test_training_parameter_updates()
    test_invalid_batch_handling()
    test_smoke_artifacts()
    test_history_consistency()
    test_checkpoint_restoration()

    print("\nAll training pipeline tests passed.")
