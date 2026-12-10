"""Data loading and global standardization for the standard GRU."""

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from starter_code.load_data import load_split


def fit_global_stats(X_train: np.ndarray) -> tuple[float, float]:
    """Compute global mean and std from finite training speeds only."""
    finite = X_train[np.isfinite(X_train)]
    mean = float(np.mean(finite, dtype=np.float64))
    std = float(np.std(finite, dtype=np.float64))
    return mean, std


def standardize(arr: np.ndarray, mean: float, std: float) -> np.ndarray:
    """Apply Z-score scaling and map NaNs to 0.0 (the training mean)."""
    scaled = (arr.astype(np.float32) - mean) / std
    return np.nan_to_num(scaled, nan=0.0).astype(np.float32)


class SpeedWindowDataset(Dataset):
    """Holds [samples, 12, 207] standardized traffic windows for one split."""

    def __init__(self, split: str, mean: float, std: float):
        raw = load_split(split)
        self.X = torch.from_numpy(standardize(raw["X"], mean, std))
        self.valid_mask = torch.from_numpy(raw["valid_mask"].astype(bool))
        self.has_targets = "Y" in raw
        self.Y = (
            torch.from_numpy(standardize(raw["Y"], mean, std))
            if self.has_targets
            else None
        )

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, idx: int):
        if self.has_targets:
            return self.X[idx], self.Y[idx], self.valid_mask[idx]
        return self.X[idx]


def build_loaders(batch_size: int = 64, seed: int = 42):
    """Create train, validation, and test DataLoaders with train-only scaling."""
    mean, std = fit_global_stats(load_split("train")["X"])

    train_ds = SpeedWindowDataset("train", mean, std)
    val_ds = SpeedWindowDataset("validation", mean, std)
    test_ds = SpeedWindowDataset("test_features", mean, std)

    gen = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, generator=gen)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, test_loader, mean, std
