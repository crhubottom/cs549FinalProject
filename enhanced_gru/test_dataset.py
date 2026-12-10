
"""Automated tests for the traffic forecasting dataset."""

import numpy as np
import torch

from torch.utils.data import (
    RandomSampler,
    SequentialSampler,
)

from enhanced_gru.preprocessing import TrafficScaler
from enhanced_gru.temporal_features import (
    build_temporal_features,
)
from enhanced_gru.dataset import (
    TrafficDataset,
    create_dataloaders,
)
from starter_code.load_data import load_split


def test_feature_configurations(scaler):
    """Verify all four ablation configurations."""

    configurations = [
        ("Standard GRU", False, False, 207),
        ("GRU + TOD", True, False, 209),
        ("GRU + DOW", False, True, 214),
        ("Enhanced GRU", True, True, 216),
    ]

    for name, tod, dow, expected in configurations:

        dataset = TrafficDataset(
            split="validation",
            scaler=scaler,
            use_time_of_day=tod,
            use_day_of_week=dow,
        )

        X, Y, mask = dataset[0]

        assert dataset.input_size == expected
        assert X.shape == (12, expected)
        assert Y.shape == (12, 207)
        assert mask.shape == (207,)

        assert X.dtype == torch.float32
        assert Y.dtype == torch.float32
        assert mask.dtype == torch.bool

        assert torch.isfinite(X).all()
        assert torch.isfinite(Y).all()

        print(f"PASS: {name} - {tuple(X.shape)}")


def test_feature_alignment(scaler):
    """Verify traffic and temporal feature concatenation."""

    raw = load_split("validation")
    dataset = TrafficDataset("validation", scaler)

    expected_traffic = scaler.transform(raw["X"])

    expected_temporal = build_temporal_features(
        raw["timestamps"]
    )

    actual = dataset.X.numpy()

    assert np.allclose(
        actual[:, :, :207],
        expected_traffic,
    )

    assert np.allclose(
        actual[:, :, 207:],
        expected_temporal,
    )

    print("PASS: Traffic and temporal feature alignment")


def test_targets_and_masks(scaler):
    """Verify target normalization and mask preservation."""

    raw = load_split("validation")
    dataset = TrafficDataset("validation", scaler)

    assert np.array_equal(
        dataset.valid_mask.numpy(),
        raw["valid_mask"],
    )

    expected_targets = scaler.transform(raw["Y"])

    assert np.allclose(
        dataset.Y.numpy(),
        expected_targets,
    )

    assert torch.isfinite(dataset.Y).all()

    print("PASS: Target and validity mask alignment")


def test_sample_order(scaler):
    """Verify original sample and sensor ordering."""

    for split in ["validation", "test_features"]:

        raw = load_split(split)
        dataset = TrafficDataset(split, scaler)

        assert np.array_equal(
            dataset.sample_ids,
            raw["sample_id"],
        )

        assert np.array_equal(
            dataset.sensor_ids,
            raw["sensor_ids"],
        )

        print(f"PASS: Sample and sensor order ({split})")


def test_dataloaders():
    """Verify batch shapes and loader behavior."""

    train, val, test, scaler = create_dataloaders(
        batch_size=64,
        seed=42,
    )

    assert len(train.dataset) == 20549
    assert len(val.dataset) == 428
    assert len(test.dataset) == 713

    assert len(train) == 322
    assert len(val) == 7
    assert len(test) == 12

    X, Y, mask = next(iter(train))

    assert X.shape == (64, 12, 216)
    assert Y.shape == (64, 12, 207)
    assert mask.shape == (64, 207)

    assert torch.isfinite(X).all()
    assert torch.isfinite(Y).all()

    print("PASS: DataLoader batch dimensions")

    # Training is shuffled; validation and test are not.
    assert isinstance(train.sampler, RandomSampler)
    assert isinstance(val.sampler, SequentialSampler)
    assert isinstance(test.sampler, SequentialSampler)

    print("PASS: DataLoader sampling strategy")

    # Test data must not contain forecasting targets.
    assert not test.dataset.has_targets
    assert test.dataset.Y is None

    test_batch = next(iter(test))

    assert test_batch.shape == (64, 12, 216)
    assert torch.isfinite(test_batch).all()

    print("PASS: Test dataset without targets")

    # Ensure no test samples are dropped or reordered.
    test_inputs = torch.cat(list(test), dim=0)

    assert test_inputs.shape == (713, 12, 216)
    assert torch.equal(test_inputs, test.dataset.X)

    print("PASS: Complete ordered test batches")

    # Ensure all validation samples are retained.
    val_count = sum(
        X.shape[0] for X, Y, mask in val
    )

    assert val_count == 428

    print("PASS: Complete validation batches")


if __name__ == "__main__":

    print("\nTesting traffic datasets...\n")

    scaler = TrafficScaler("global").fit(
        load_split("train")["X"]
    )

    test_feature_configurations(scaler)
    test_feature_alignment(scaler)
    test_targets_and_masks(scaler)
    test_sample_order(scaler)
    test_dataloaders()

    print("\nAll dataset tests passed.")
