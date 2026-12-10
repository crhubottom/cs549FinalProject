
"""Automated tests for traffic speed preprocessing."""

import numpy as np

from enhanced_gru.preprocessing import TrafficScaler
from starter_code.load_data import load_split


def test_global_normalization(X):
    """Verify global normalization statistics."""

    scaler = TrafficScaler("global")
    normalized = scaler.fit_transform(X)

    observed = normalized[np.isfinite(X)]

    assert normalized.shape == X.shape
    assert normalized.dtype == np.float32
    assert np.isfinite(normalized).all()

    assert np.isclose(
        observed.mean(), 0.0, atol=1e-5
    )

    assert np.isclose(
        observed.std(), 1.0, atol=1e-5
    )

    print("PASS: Global normalization")


def test_per_sensor_normalization(X):
    """Verify sensor-specific normalization."""

    scaler = TrafficScaler("per_sensor")
    normalized = scaler.fit_transform(X)

    num_sensors = X.shape[-1]

    assert scaler.mean.shape == (num_sensors,)
    assert scaler.std.shape == (num_sensors,)
    assert normalized.shape == X.shape
    assert np.isfinite(normalized).all()

    for sensor in range(num_sensors):

        observed = normalized[:, :, sensor][
            np.isfinite(X[:, :, sensor])
        ]

        assert np.isclose(
            observed.mean(), 0.0, atol=1e-5
        )

        assert np.isclose(
            observed.std(), 1.0, atol=1e-5
        )

    print("PASS: Per-sensor normalization")


def test_missing_values():
    """Verify missing values are replaced safely."""

    X = np.array(
        [[[40.0, np.nan],
          [60.0, 50.0],
          [np.inf, 70.0]]],
        dtype=np.float32,
    )

    scaler = TrafficScaler("global")
    normalized = scaler.fit_transform(X)

    missing = ~np.isfinite(X)

    assert np.isfinite(normalized).all()
    assert np.all(normalized[missing] == 0.0)

    print("PASS: Missing-value handling")


def test_inverse_transformation(X):
    """Verify recovery of original traffic speeds."""

    for mode in ["global", "per_sensor"]:

        scaler = TrafficScaler(mode).fit(X)

        sample = X[:100]
        normalized = scaler.transform(sample)
        restored = scaler.inverse_transform(normalized)

        observed = np.isfinite(sample)

        assert np.allclose(
            sample[observed],
            restored[observed],
            atol=1e-5,
        )

        print(f"PASS: Inverse transformation ({mode})")


def test_constant_values():
    """Prevent division by zero."""

    X = np.full(
        (4, 12, 3), 60.0, dtype=np.float32
    )

    for mode in ["global", "per_sensor"]:

        scaler = TrafficScaler(mode)
        normalized = scaler.fit_transform(X)

        assert np.isfinite(normalized).all()
        assert np.all(normalized == 0.0)

    print("PASS: Constant-value handling")


def test_unfitted_scaler():
    """Prevent transformation before fitting."""

    scaler = TrafficScaler()
    X = np.ones((2, 12, 3), dtype=np.float32)

    try:
        scaler.transform(X)
    except RuntimeError:
        print("PASS: Unfitted scaler protection")
    else:
        raise AssertionError(
            "Expected RuntimeError before fitting."
        )


def test_dataset_splits(X):
    """Apply training statistics to validation and test."""

    for mode in ["global", "per_sensor"]:

        scaler = TrafficScaler(mode).fit(X)

        original_mean = scaler.mean.copy()
        original_std = scaler.std.copy()

        for name in ["validation", "test_features"]:

            data = load_split(name)
            normalized = scaler.transform(data["X"])

            assert normalized.shape == data["X"].shape
            assert normalized.dtype == np.float32
            assert np.isfinite(normalized).all()

            # Ensure training statistics remain unchanged.
            assert np.array_equal(
                scaler.mean, original_mean
            )

            assert np.array_equal(
                scaler.std, original_std
            )

            print(
                f"PASS: {name} ({mode}) "
                f"- {normalized.shape}"
            )


if __name__ == "__main__":

    print("\nTesting traffic preprocessing...\n")

    X_train = load_split("train")["X"]

    test_global_normalization(X_train)
    test_per_sensor_normalization(X_train)
    test_missing_values()
    test_inverse_transformation(X_train)
    test_constant_values()
    test_unfitted_scaler()
    test_dataset_splits(X_train)

    print("\nAll preprocessing tests passed.")
