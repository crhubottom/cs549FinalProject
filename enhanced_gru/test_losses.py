
"""Automated tests for masked traffic forecasting losses."""

import numpy as np
import torch

from enhanced_gru.losses import masked_mae
from enhanced_gru.preprocessing import TrafficScaler
from starter_code.load_data import load_split


def test_basic_masked_mae():
    """Verify MAE with missing targets."""

    p = torch.tensor([[[58., 50., 55., 62.]]])
    y = torch.tensor(
        [[[60., 45., float("nan"), 65.]]]
    )
    m = torch.tensor([[True, True, False, True]])

    loss = masked_mae(p, y, m)

    assert torch.isclose(
        loss, torch.tensor(10.0 / 3.0)
    )

    print("PASS: Basic masked MAE")


def test_global_scaling():
    """Verify conversion to mph using global scaling."""

    p = torch.tensor([[[1., 2.]]])
    y = torch.zeros_like(p)
    m = torch.tensor([[True, True]])

    assert masked_mae(p, y, m).item() == 1.5

    assert masked_mae(
        p, y, m, scale=10.0
    ).item() == 15.0

    print("PASS: Global normalization scaling")


def test_per_sensor_scaling():
    """Verify sensor-specific error scaling."""

    p = torch.tensor([[[1., 2.]]])
    y = torch.zeros_like(p)
    m = torch.tensor([[True, True]])

    loss = masked_mae(
        p, y, m, scale=[10.0, 20.0]
    )

    assert loss.item() == 25.0

    print("PASS: Per-sensor normalization scaling")


def test_gradient_propagation():
    """Verify gradients exclude invalid targets."""

    p = torch.tensor(
        [[[58., 50., 55., 62.]]],
        requires_grad=True,
    )

    y = torch.tensor(
        [[[60., 45., float("nan"), 65.]]]
    )

    m = torch.tensor([[True, True, False, True]])

    loss = masked_mae(p, y, m)
    loss.backward()

    expected = torch.tensor(
        [[[-1/3, 1/3, 0.0, -1/3]]]
    )

    assert torch.isfinite(p.grad).all()
    assert torch.allclose(p.grad, expected)

    print("PASS: Gradient propagation")


def test_empty_mask():
    """Verify safe handling of completely invalid batches."""

    p = torch.ones(
        (1, 12, 3), requires_grad=True
    )

    y = torch.full(
        (1, 12, 3), float("nan")
    )

    m = torch.zeros(
        (1, 3), dtype=torch.bool
    )

    loss = masked_mae(p, y, m)
    loss.backward()

    assert loss.item() == 0.0
    assert torch.all(p.grad == 0)

    print("PASS: Completely invalid batch")


def test_multiple_horizons():
    """Verify mask expansion across forecast horizons."""

    p = torch.tensor([
        [[1., 100.],
         [2., 200.],
         [3., 300.]]
    ])

    y = torch.zeros_like(p)
    m = torch.tensor([[True, False]])

    loss = masked_mae(p, y, m)

    assert loss.item() == 2.0

    print("PASS: Mask expansion across horizons")


def expect_value_error(function):
    """Verify that invalid inputs raise ValueError."""

    try:
        function()
    except ValueError:
        return

    raise AssertionError("Expected ValueError.")


def test_invalid_inputs():
    """Verify input validation."""

    p = torch.ones((2, 12, 3))
    y = torch.zeros_like(p)
    m = torch.ones((2, 3), dtype=torch.bool)

    expect_value_error(
        lambda: masked_mae(p, y[:, :6], m)
    )

    expect_value_error(
        lambda: masked_mae(p, y, m[:, :2])
    )

    expect_value_error(
        lambda: masked_mae(p, y, m.float())
    )

    expect_value_error(
        lambda: masked_mae(p, y, m, scale=-1.0)
    )

    expect_value_error(
        lambda: masked_mae(p, y, m, scale=[1., 2.])
    )

    expect_value_error(
        lambda: masked_mae(
            p, y, m, scale=float("nan")
        )
    )

    print("PASS: Invalid input protection")


def test_nonfinite_valid_values():
    """Reject non-finite values in valid observations."""

    p = torch.tensor([[[1., float("nan")]]])
    y = torch.zeros_like(p)
    m = torch.tensor([[True, True]])

    expect_value_error(
        lambda: masked_mae(p, y, m)
    )

    expect_value_error(
        lambda: masked_mae(y, p, m)
    )

    print("PASS: Non-finite valid value protection")


def test_persistence_baseline():
    """Compare masked MAE against the persistence benchmark."""

    raw = load_split("validation")

    X = raw["X"]
    Y = raw["Y"]
    mask = raw["valid_mask"]

    # Repeat the final historical observation.
    predictions = np.repeat(
        X[:, -1:, :],
        Y.shape[1],
        axis=1,
    )

    expanded_mask = np.broadcast_to(
        mask[:, None, :], Y.shape
    )

    # Reproduce the official masked MAE calculation.
    reference_mae = np.mean(
        np.abs(
            predictions[expanded_mask]
            - Y[expanded_mask]
        )
    )

    loss = masked_mae(
        torch.from_numpy(predictions),
        torch.from_numpy(Y),
        torch.from_numpy(mask),
    )

    assert np.isclose(
        loss.item(), reference_mae, atol=1e-5
    )

    assert np.isclose(
        loss.item(), 3.8694, atol=1e-4
    )

    print(
        f"PASS: Persistence baseline MAE "
        f"({loss.item():.4f} mph)"
    )


def test_normalized_baseline():
    """Verify MAE consistency after normalization."""

    X_train = load_split("train")["X"]
    raw = load_split("validation")

    Y = raw["Y"]
    mask = torch.from_numpy(raw["valid_mask"])

    predictions = np.repeat(
        raw["X"][:, -1:, :],
        Y.shape[1],
        axis=1,
    )

    for mode in ["global", "per_sensor"]:

        scaler = TrafficScaler(mode).fit(X_train)

        p = torch.from_numpy(
            scaler.transform(predictions)
        )

        y = torch.from_numpy(
            scaler.transform(Y)
        )

        loss = masked_mae(
            p, y, mask, scale=scaler.std
        )

        assert np.isclose(
            loss.item(), 3.8694, atol=1e-4
        )

        print(
            f"PASS: Normalized persistence MAE "
            f"({mode}) - {loss.item():.4f} mph"
        )


if __name__ == "__main__":

    print("\nTesting masked loss functions...\n")

    test_basic_masked_mae()
    test_global_scaling()
    test_per_sensor_scaling()
    test_gradient_propagation()
    test_empty_mask()
    test_multiple_horizons()
    test_invalid_inputs()
    test_nonfinite_valid_values()
    test_persistence_baseline()
    test_normalized_baseline()

    print("\nAll masked loss tests passed.")
