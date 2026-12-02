"""Quick sanity checks for standard_gru dataset, model, and masked loss."""

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from standard_gru.dataset import build_loaders, fit_global_stats
from standard_gru.model import StandardGRU
from standard_gru.train import masked_l1_loss
from starter_code.load_data import load_split


def main():
    mean, std = fit_global_stats(load_split("train")["X"])
    assert np.isclose(mean, 58.585, atol=1e-3)
    assert np.isclose(std, 12.811, atol=1e-3)
    print(f"PASS: scaler stats ({mean:.3f}, {std:.3f})")

    _, val_loader, test_loader, _, _ = build_loaders(batch_size=16, seed=42)
    X, Y, mask = next(iter(val_loader))
    assert X.shape == (16, 12, 207) and Y.shape == (16, 12, 207)
    assert mask.shape == (16, 207) and torch.isfinite(X).all()

    model = StandardGRU(hidden_size=256, num_layers=1)
    pred = model(X)
    assert pred.shape == (16, 12, 207)

    loss = masked_l1_loss(pred, Y, mask, std)
    assert torch.isfinite(loss) and loss.item() > 0

    X_test = next(iter(test_loader))
    assert X_test.shape[1:] == (12, 207)
    print("PASS: dataloaders, StandardGRU forward pass, and masked L1 loss")


if __name__ == "__main__":
    main()
