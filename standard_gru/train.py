#!/usr/bin/env python3
"""Train and evaluate the standard GRU model (CS549 Group 3).

Default config is the tuned winner from our hyperparameter + multi-seed sweep:
    hidden_size=256, num_layers=1, lr=1e-3, batch_size=64, grad_clip=1.0

Usage:
    python standard_gru/train.py
    python standard_gru/train.py --hidden-size 128 --num-layers 2 --name gru_h128_l2
"""

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from starter_code.create_submission import build_submission
from starter_code.evaluate_validation import evaluate_predictions
from standard_gru.dataset import build_loaders
from standard_gru.model import StandardGRU

MAX_SPEED = 70.0


def pick_device(choice: str) -> torch.device:
    if choice == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(choice)


def masked_l1_loss(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, std: float) -> torch.Tensor:
    """Mean absolute error in mph over valid (sample, sensor) entries only."""
    m = mask.unsqueeze(1).expand_as(pred)
    return torch.abs(pred[m] - target[m]).mean() * std


def run_epoch(model, loader, optimizer, device, std: float, grad_clip: float) -> float:
    model.train()
    err_sum, n_valid = 0.0, 0

    for X, Y, mask in loader:
        X, Y, mask = X.to(device), Y.to(device), mask.to(device)
        count = int(mask.sum().item()) * Y.shape[1]
        if count == 0:
            continue

        optimizer.zero_grad(set_to_none=True)
        loss = masked_l1_loss(model(X), Y, mask, std)
        loss.backward()

        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        err_sum += loss.item() * count
        n_valid += count

    return err_sum / n_valid


@torch.no_grad()
def eval_val_mae(model, loader, device, std: float) -> float:
    model.eval()
    err_sum, n_valid = 0.0, 0

    for X, Y, mask in loader:
        X, Y, mask = X.to(device), Y.to(device), mask.to(device)
        count = int(mask.sum().item()) * Y.shape[1]
        if count == 0:
            continue
        loss = masked_l1_loss(model(X), Y, mask, std)
        err_sum += loss.item() * count
        n_valid += count

    return err_sum / n_valid


@torch.no_grad()
def predict_mph(model, loader, device, mean: float, std: float) -> np.ndarray:
    model.eval()
    chunks = []
    for batch in loader:
        X = batch[0] if isinstance(batch, (list, tuple)) else batch
        chunks.append(model(X.to(device)).cpu())
    preds = torch.cat(chunks, dim=0).numpy() * std + mean
    return np.clip(preds, 0.0, MAX_SPEED).astype(np.float32)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Train the standard GRU.")
    p.add_argument("--hidden-size", type=int, default=256)
    p.add_argument("--num-layers", type=int, default=1)
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    p.add_argument("--name", default="gru_standard")
    p.add_argument("--skip-submission", action="store_true")
    return p.parse_args(argv)


def train_model(args) -> dict:
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = pick_device(args.device)
    out_dir = ROOT / "outputs" / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "best.pt"

    train_loader, val_loader, test_loader, mean, std = build_loaders(
        batch_size=args.batch_size,
        seed=args.seed,
    )

    model = StandardGRU(
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
        dropout=args.dropout,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    print(
        f"\n[{args.name}] device={device} | params={n_params:,} | "
        f"hidden={args.hidden_size}, layers={args.num_layers}, lr={args.lr}, "
        f"bs={args.batch_size}, wd={args.weight_decay}, seed={args.seed}"
    )

    best_mae, best_epoch, stale = float("inf"), 0, 0
    history = []
    t0 = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        ep_t0 = time.perf_counter()
        tr_mae = run_epoch(model, train_loader, optimizer, device, std, args.grad_clip)
        va_mae = eval_val_mae(model, val_loader, device, std)
        ep_sec = round(time.perf_counter() - ep_t0, 2)

        improved = va_mae < best_mae
        if improved:
            best_mae, best_epoch, stale = va_mae, epoch, 0
            torch.save(model.state_dict(), ckpt_path)
        else:
            stale += 1

        history.append({
            "epoch": epoch,
            "train_mae": round(tr_mae, 4),
            "val_mae": round(va_mae, 4),
            "seconds": ep_sec,
        })
        tag = " *" if improved else ""
        print(f"  epoch {epoch:02d}/{args.epochs:02d}  train={tr_mae:.4f}  val={va_mae:.4f}  ({ep_sec:.1f}s){tag}", flush=True)

        if stale >= args.patience:
            print(f"  early stop at epoch {epoch} (best={best_epoch})")
            break

    total_sec = round(time.perf_counter() - t0, 2)
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))

    val_pred = predict_mph(model, val_loader, device, mean, std)
    metrics = evaluate_predictions(val_pred)

    pred_dir = ROOT / "predictions"
    pred_dir.mkdir(exist_ok=True)
    np.save(pred_dir / f"{args.name}_val.npy", val_pred)

    if not args.skip_submission:
        test_pred = predict_mph(model, test_loader, device, mean, std)
        build_submission(test_pred, out_path=out_dir / "submission.csv")

    result = {
        "name": args.name,
        "device": str(device),
        "parameters": n_params,
        "best_epoch": best_epoch,
        "train_seconds": total_sec,
        "validation": metrics,
        "config": vars(args),
        "history": history,
    }
    with open(out_dir / "results.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    return result


def main():
    train_model(parse_args())


if __name__ == "__main__":
    main()
