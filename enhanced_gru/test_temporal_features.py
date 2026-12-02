
"""Tests for temporal feature engineering."""

import numpy as np

from enhanced_gru.temporal_features import build_temporal_features
from starter_code.load_data import load_split


def test_feature_configurations():
    """Verify all four ablation configurations."""

    timestamps = load_split("train")["timestamps"]

    configurations = [
        ("Standard GRU", False, False, 0),
        ("GRU + TOD", True, False, 2),
        ("GRU + DOW", False, True, 7),
        ("Enhanced GRU", True, True, 9),
    ]

    for name, tod, dow, expected in configurations:

        features = build_temporal_features(
            timestamps,
            use_time_of_day=tod,
            use_day_of_week=dow,
        )

        assert features.shape == (
            len(timestamps), 12, expected
        )

        assert features.dtype == np.float32
        assert np.isfinite(features).all()

        print(f"PASS: {name} - {features.shape}")


def test_midnight_transition():
    """Verify time and weekday changes across midnight."""

    timestamps = np.array(
        ["2012-03-02T00:05:00"],
        dtype="datetime64[ns]",
    )

    features = build_temporal_features(
        timestamps,
        history_steps=3,
    )

    # Historical timestamps:
    # Thursday 23:55
    # Friday   00:00
    # Friday   00:05

    assert np.argmax(features[0, 0, 2:]) == 3
    assert np.argmax(features[0, 1, 2:]) == 4
    assert np.argmax(features[0, 2, 2:]) == 4

    assert np.allclose(
        features[0, 1, :2],
        [0.0, 1.0],
        atol=1e-6,
    )

    print("PASS: Midnight and weekday transition")


def test_all_dataset_splits():
    """Verify temporal features for every released split."""

    for name in ["train", "validation", "test_features"]:

        data = load_split(name)
        features = build_temporal_features(
            data["timestamps"]
        )

        assert features.shape == (
            data["X"].shape[0], 12, 9
        )

        assert np.isfinite(features).all()

        # Sine and cosine must remain on the unit circle.
        assert np.allclose(
            features[:, :, 0] ** 2
            + features[:, :, 1] ** 2,
            1.0,
            atol=1e-6,
        )

        # Exactly one weekday must be active.
        assert np.all(
            features[:, :, 2:].sum(axis=-1) == 1
        )

        print(f"PASS: {name} - {features.shape}")


if __name__ == "__main__":

    print("\nTesting temporal features...\n")

    test_feature_configurations()
    test_midnight_transition()
    test_all_dataset_splits()

    print("\nAll temporal feature tests passed.")
