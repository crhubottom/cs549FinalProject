
"""PyTorch datasets for temporal-aware traffic forecasting."""

import numpy as np
import torch

from torch.utils.data import Dataset, DataLoader

from enhanced_gru.preprocessing import TrafficScaler
from enhanced_gru.temporal_features import (
    build_temporal_features,
)
from starter_code.load_data import load_split


class TrafficDataset(Dataset):
    """Prepare traffic inputs, targets, and validity masks."""

    def __init__(
        self,
        split: str,
        scaler: TrafficScaler,
        use_time_of_day: bool = True,
        use_day_of_week: bool = True,
    ):

        if split not in (
            "train", "validation", "test_features"
        ):
            raise ValueError("Invalid dataset split.")

        data = load_split(split)

        self.split = split
        self.has_targets = "Y" in data

        # Normalize historical traffic observations.
        X = scaler.transform(data["X"])

        # Generate temporal features.
        temporal = build_temporal_features(
            data["timestamps"],
            history_steps=X.shape[1],
            use_time_of_day=use_time_of_day,
            use_day_of_week=use_day_of_week,
        )

        # Combine traffic speeds and temporal features.
        X = np.concatenate(
            [X, temporal], axis=-1
        )

        self.X = torch.from_numpy(X)
        self.input_size = X.shape[-1]

        # Preserve original sample and sensor ordering.
        self.sample_ids = data["sample_id"]
        self.sensor_ids = data["sensor_ids"]

        self.valid_mask = torch.from_numpy(
            data["valid_mask"].astype(bool)
        )

        if self.has_targets:

            Y = data["Y"]

            # Verify that all officially valid targets
            # contain finite observations.
            valid = np.broadcast_to(
                data["valid_mask"][:, None, :],
                Y.shape,
            )

            if not np.isfinite(Y[valid]).all():
                raise ValueError(
                    "Non-finite values in valid targets."
                )

            # Normalize targets using training statistics.
            Y = scaler.transform(Y)

            self.Y = torch.from_numpy(Y)

        else:
            self.Y = None

    def __len__(self):
        """Return the number of samples."""

        return len(self.X)

    def __getitem__(self, index):
        """Return one forecasting sample."""

        if self.has_targets:
            return (
                self.X[index],
                self.Y[index],
                self.valid_mask[index],
            )

        return self.X[index]


def create_dataloaders(
    batch_size: int = 64,
    normalization: str = "global",
    use_time_of_day: bool = True,
    use_day_of_week: bool = True,
    num_workers: int = 0,
    seed: int = 42,
):
    """Create training, validation, and testing loaders."""

    # Fit normalization using training inputs only.
    train_data = load_split("train")

    scaler = TrafficScaler(normalization)
    scaler.fit(train_data["X"])

    del train_data

    datasets = {}

    for split in [
        "train", "validation", "test_features"
    ]:

        datasets[split] = TrafficDataset(
            split=split,
            scaler=scaler,
            use_time_of_day=use_time_of_day,
            use_day_of_week=use_day_of_week,
        )

    generator = torch.Generator()
    generator.manual_seed(seed)

    train_loader = DataLoader(
        datasets["train"],
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        generator=generator,
        drop_last=False,
    )

    val_loader = DataLoader(
        datasets["validation"],
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        drop_last=False,
    )

    test_loader = DataLoader(
        datasets["test_features"],
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        drop_last=False,
    )

    return (
        train_loader,
        val_loader,
        test_loader,
        scaler,
    )
