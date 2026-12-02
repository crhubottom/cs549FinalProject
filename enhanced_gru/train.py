
"""Training pipeline for temporal-aware traffic GRU models."""

import argparse
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import torch

from enhanced_gru.dataset import create_dataloaders
from enhanced_gru.model import TrafficGRU
from enhanced_gru.losses import masked_mae


# Official validation persistence benchmark.
PERSISTENCE_MAE = 3.8694


def set_seed(seed: int):
    """Set random seeds for reproducible experiments."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def resolve_device(device_name: str):
    """Select the requested computing device."""

    if device_name == "auto":

        return torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

    if device_name == "cuda":

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available.")

    return torch.device(device_name)


def get_temporal_configuration(experiment: str):
    """Return temporal feature flags for each experiment."""

    configurations = {
        "standard": (False, False),
        "tod": (True, False),
        "dow": (False, True),
        "enhanced": (True, True),
    }

    if experiment not in configurations:
        raise ValueError("Invalid experiment configuration.")

    return configurations[experiment]


def train_one_epoch(
    model,
    loader,
    optimizer,
    device,
    scale,
    grad_clip=1.0,
    max_batches=None,
):
    """Train the model for one epoch."""

    model.train()

    total_absolute_error = 0.0
    total_valid_entries = 0

    for batch_index, (X, Y, mask) in enumerate(loader):

        if max_batches is not None:
            if batch_index >= max_batches:
                break

        X = X.to(device)
        Y = Y.to(device)
        mask = mask.to(device)

        # Count valid targets across all forecast horizons.
        valid_entries = int(
            mask.sum().item() * Y.shape[1]
        )

        # Completely invalid batches must not update weights.
        if valid_entries == 0:
            continue

        optimizer.zero_grad(set_to_none=True)

        predictions = model(X)

        loss = masked_mae(
            predictions,
            Y,
            mask,
            scale=scale,
        )

        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite training loss.")

        loss.backward()

        # Prevent excessively large gradient updates.
        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=grad_clip,
            error_if_nonfinite=True,
        )

        optimizer.step()

        # Accumulate errors weighted by valid target count.
        total_absolute_error += (
            loss.item() * valid_entries
        )

        total_valid_entries += valid_entries

    if total_valid_entries == 0:
        raise RuntimeError("No valid training targets.")

    return total_absolute_error / total_valid_entries


@torch.no_grad()
def evaluate(model, loader, device, scale):
    """Evaluate masked MAE over the full validation set."""

    model.eval()

    total_absolute_error = 0.0
    total_valid_entries = 0

    for X, Y, mask in loader:

        X = X.to(device)
        Y = Y.to(device)
        mask = mask.to(device)

        valid_entries = int(
            mask.sum().item() * Y.shape[1]
        )

        if valid_entries == 0:
            continue

        predictions = model(X)

        loss = masked_mae(
            predictions,
            Y,
            mask,
            scale=scale,
        )

        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite validation loss.")

        total_absolute_error += (
            loss.item() * valid_entries
        )

        total_valid_entries += valid_entries

    if total_valid_entries == 0:
        raise RuntimeError("No valid validation targets.")

    return total_absolute_error / total_valid_entries


def save_checkpoint(
    path,
    model,
    optimizer,
    scaler,
    model_config,
    experiment_config,
    epoch,
    val_mae,
):
    """Save the best model and preprocessing statistics."""

    checkpoint = {
        "epoch": epoch,
        "validation_mae": val_mae,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "model_config": model_config,
        "experiment_config": experiment_config,
        "scaler": {
            "mode": scaler.mode,
            "mean": torch.as_tensor(scaler.mean),
            "std": torch.as_tensor(scaler.std),
        },
    }

    torch.save(checkpoint, path)


def write_history(path, history):
    """Save epoch-level training results to CSV."""

    fieldnames = [
        "epoch",
        "train_mae",
        "validation_mae",
        "epoch_seconds",
        "is_best",
    ]

    with open(path, "w", newline="", encoding="utf-8") as file:

        writer = csv.DictWriter(
            file, fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(history)


def parse_args():
    """Define command-line training arguments."""

    parser = argparse.ArgumentParser(
        description="Train a temporal-aware traffic GRU."
    )

    parser.add_argument(
        "--experiment",
        choices=["standard", "tod", "dow", "enhanced"],
        default="enhanced",
    )

    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--hidden-size", type=int, default=128)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0)

    parser.add_argument(
        "--normalization",
        choices=["global", "per_sensor"],
        default="global",
    )

    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto",
    )

    parser.add_argument(
        "--output-dir",
        type=str,
        default="enhanced_gru/results",
    )

    parser.add_argument(
        "--max-train-batches",
        type=int,
        default=None,
        help="Limit training batches for smoke testing.",
    )

    parser.add_argument(
        "--threads",
        type=int,
        default=None,
        help="Number of PyTorch CPU threads.",
    )

    return parser.parse_args()


def validate_args(args):
    """Reject invalid training settings."""

    positive_values = [
        args.epochs,
        args.batch_size,
        args.lr,
        args.hidden_size,
        args.num_layers,
        args.patience,
        args.grad_clip,
    ]

    if any(
        not np.isfinite(value) or value <= 0
        for value in positive_values
    ):
        raise ValueError(
            "Training hyperparameters must be positive and finite."
        )

    if not 0.0 <= args.dropout < 1.0:
        raise ValueError("Invalid dropout probability.")

    if args.num_workers < 0:
        raise ValueError("Invalid number of workers.")

    if not 0 <= args.seed < 2**32:
        raise ValueError("Invalid random seed.")

    if args.max_train_batches is not None:
        if args.max_train_batches < 1:
            raise ValueError("Invalid training batch limit.")

    if args.threads is not None:
        if args.threads < 1:
            raise ValueError("Invalid CPU thread count.")


def main():
    """Run a complete training experiment."""

    args = parse_args()
    validate_args(args)

    set_seed(args.seed)

    if args.threads is not None:
        torch.set_num_threads(args.threads)

    device = resolve_device(args.device)

    use_tod, use_dow = get_temporal_configuration(
        args.experiment
    )

    # Keep smoke-test results separate from full experiments.
    run_name = f"{args.experiment}_seed{args.seed}"

    if args.max_train_batches is not None:
        run_name += "_smoke"

    output_dir = Path(args.output_dir) / run_name

    # Prevent accidental overwriting of existing experiments.
    output_dir.mkdir(parents=True, exist_ok=False)

    experiment_config = vars(args).copy()

    experiment_config.update({
        "resolved_device": str(device),
        "use_time_of_day": use_tod,
        "use_day_of_week": use_dow,
        "torch_threads": torch.get_num_threads(),
        "torch_version": str(torch.__version__),
        "numpy_version": np.__version__,
    })

    print("\nTraffic GRU training")
    print("=" * 60)
    print(f"Experiment:       {args.experiment}")
    print(f"Device:           {device}")
    print(f"CPU threads:      {torch.get_num_threads()}")
    print(f"Time of day:      {use_tod}")
    print(f"Day of week:      {use_dow}")
    print(f"Normalization:    {args.normalization}")
    print(f"Random seed:      {args.seed}")
    print(f"Maximum epochs:   {args.epochs}")
    print(f"Output directory: {output_dir}")

    if args.max_train_batches is not None:
        print(
            f"SMOKE TEST: {args.max_train_batches} "
            "training batches per epoch"
        )

    print("\nLoading datasets...")

    train_loader, val_loader, test_loader, scaler = (
        create_dataloaders(
            batch_size=args.batch_size,
            normalization=args.normalization,
            use_time_of_day=use_tod,
            use_day_of_week=use_dow,
            num_workers=args.num_workers,
            seed=args.seed,
        )
    )

    model_config = {
        "input_size": train_loader.dataset.input_size,
        "hidden_size": args.hidden_size,
        "num_layers": args.num_layers,
        "num_sensors": 207,
        "history_steps": 12,
        "forecast_steps": 12,
        "dropout": args.dropout,
    }

    model = TrafficGRU(**model_config).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.lr,
    )

    scale = torch.as_tensor(
        scaler.std,
        dtype=torch.float32,
        device=device,
    )

    print(f"Training samples:   {len(train_loader.dataset)}")
    print(f"Validation samples: {len(val_loader.dataset)}")
    print(f"Test samples:       {len(test_loader.dataset)}")
    print(f"Input features:     {model.input_size}")
    print(f"Model parameters:   {model.count_parameters():,}")

    # Test data is not used for training or model selection.
    del test_loader

    experiment_config["model_config"] = model_config
    experiment_config["trainable_parameters"] = (
        model.count_parameters()
    )

    with open(
        output_dir / "config.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(experiment_config, file, indent=4)

    history = []

    best_val_mae = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0

    checkpoint_path = output_dir / "best_model.pt"

    # Measure the untrained model on the full validation set.
    initial_val_mae = evaluate(
        model, val_loader, device, scale
    )

    print(
        f"\nInitial validation MAE: "
        f"{initial_val_mae:.4f} mph"
    )

    print(
        f"Persistence benchmark: "
        f"{PERSISTENCE_MAE:.4f} mph"
    )

    print("\nStarting training...\n")

    training_start = time.perf_counter()

    for epoch in range(1, args.epochs + 1):

        epoch_start = time.perf_counter()

        train_mae = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            device=device,
            scale=scale,
            grad_clip=args.grad_clip,
            max_batches=args.max_train_batches,
        )

        val_mae = evaluate(
            model,
            val_loader,
            device,
            scale,
        )

        improved = val_mae < best_val_mae

        if improved:

            best_val_mae = val_mae
            best_epoch = epoch
            epochs_without_improvement = 0

            save_checkpoint(
                path=checkpoint_path,
                model=model,
                optimizer=optimizer,
                scaler=scaler,
                model_config=model_config,
                experiment_config=experiment_config,
                epoch=epoch,
                val_mae=val_mae,
            )

        else:

            epochs_without_improvement += 1

        epoch_seconds = (
            time.perf_counter() - epoch_start
        )

        history.append({
            "epoch": epoch,
            "train_mae": train_mae,
            "validation_mae": val_mae,
            "epoch_seconds": epoch_seconds,
            "is_best": improved,
        })

        write_history(
            output_dir / "history.csv",
            history,
        )

        best_marker = " | BEST" if improved else ""

        print(
            f"Epoch {epoch:02d}/{args.epochs:02d} | "
            f"Train MAE: {train_mae:.4f} | "
            f"Val MAE: {val_mae:.4f} | "
            f"Time: {epoch_seconds:.2f}s"
            f"{best_marker}",
            flush=True,
        )

        if epochs_without_improvement >= args.patience:

            print(
                f"\nEarly stopping at epoch {epoch}."
            )

            break

    training_seconds = (
        time.perf_counter() - training_start
    )

    improvement = (
        (PERSISTENCE_MAE - best_val_mae)
        / PERSISTENCE_MAE
        * 100.0
    )

    summary = {
        "experiment": args.experiment,
        "seed": args.seed,
        "smoke_test": args.max_train_batches is not None,
        "initial_validation_mae": initial_val_mae,
        "best_validation_mae": best_val_mae,
        "best_epoch": best_epoch,
        "epochs_completed": len(history),
        "persistence_mae": PERSISTENCE_MAE,
        "improvement_over_persistence_percent": improvement,
        "training_seconds": training_seconds,
        "trainable_parameters": model.count_parameters(),
        "checkpoint": str(checkpoint_path),
    }

    with open(
        output_dir / "summary.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(summary, file, indent=4)

    print("\nTraining completed")
    print("=" * 60)
    print(f"Best epoch:           {best_epoch}")
    print(f"Best validation MAE:  {best_val_mae:.4f} mph")
    print(f"Persistence MAE:      {PERSISTENCE_MAE:.4f} mph")
    print(f"Relative improvement: {improvement:.2f}%")
    print(f"Training time:        {training_seconds:.2f}s")
    print(f"Checkpoint:           {checkpoint_path}")
    print(f"Results directory:    {output_dir}")


if __name__ == "__main__":
    main()
