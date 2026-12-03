
"""Prediction and official evaluation for trained traffic GRU models."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from enhanced_gru.dataset import TrafficDataset
from enhanced_gru.model import TrafficGRU
from enhanced_gru.preprocessing import TrafficScaler
from enhanced_gru.train import resolve_device

from starter_code.load_data import load_split
from starter_code.evaluate_validation import evaluate_predictions
from starter_code.create_submission import build_submission


MIN_SPEED = 0.0
MAX_SPEED = 70.0


def load_checkpoint(checkpoint_path, device):
    """Restore the trained model, scaler, and experiment configuration."""

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    model = TrafficGRU(**checkpoint["model_config"])

    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()

    scaler_state = checkpoint["scaler"]

    scaler = TrafficScaler(mode=scaler_state["mode"])
    scaler.mean = scaler_state["mean"].cpu().numpy()
    scaler.std = scaler_state["std"].cpu().numpy()

    return model, scaler, checkpoint


def create_prediction_loader(
    split,
    scaler,
    experiment_config,
    batch_size=64,
):
    """Create a DataLoader that preserves original sample order."""

    dataset = TrafficDataset(
        split=split,
        scaler=scaler,
        use_time_of_day=experiment_config["use_time_of_day"],
        use_day_of_week=experiment_config["use_day_of_week"],
    )

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        drop_last=False,
    )

    return loader


@torch.no_grad()
def predict_mph(model, loader, scaler, device, clip=True):
    """Generate predictions in original traffic speed units."""

    model.eval()
    chunks = []

    for batch in loader:

        if isinstance(batch, (tuple, list)):
            X = batch[0]
        else:
            X = batch

        X = X.to(device)

        predictions = model(X)

        chunks.append(predictions.cpu().numpy())

    if not chunks:
        raise ValueError("Prediction dataset is empty.")

    predictions = np.concatenate(chunks, axis=0)

    predictions = scaler.inverse_transform(predictions)

    if not np.isfinite(predictions).all():
        raise ValueError("Predictions contain NaN or infinite values.")

    if clip:
        predictions = np.clip(
            predictions,
            MIN_SPEED,
            MAX_SPEED,
        )

    return predictions.astype(np.float32, copy=False)


def compute_horizon_mae(predictions, targets, valid_mask):
    """Calculate masked MAE separately for each forecast horizon."""

    if predictions.shape != targets.shape:
        raise ValueError("Prediction and target shapes must match.")

    if predictions.ndim != 3:
        raise ValueError("Expected predictions with shape (N, H, S).")

    num_samples, horizon, num_sensors = predictions.shape

    if valid_mask.shape != (num_samples, num_sensors):
        raise ValueError("Invalid validity mask shape.")

    if valid_mask.dtype != np.bool_:
        raise ValueError("Validity mask must be boolean.")

    if not valid_mask.any():
        raise ValueError("No valid targets available.")

    results = {}

    for h in range(horizon):

        predicted = predictions[:, h, :][valid_mask]
        actual = targets[:, h, :][valid_mask]

        if not np.isfinite(predicted).all():
            raise ValueError("Non-finite valid predictions.")

        if not np.isfinite(actual).all():
            raise ValueError("Non-finite valid targets.")

        mae = np.mean(
            np.abs(predicted - actual),
            dtype=np.float64,
        )

        results[f"h{h + 1:02d}"] = float(mae)

    return results


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate a trained traffic GRU checkpoint."
    )

    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--split",
        choices=["validation", "test_features", "both"],
        default="validation",
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
    )

    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto",
    )

    parser.add_argument(
        "--threads",
        type=int,
        default=4,
    )

    parser.add_argument(
        "--submission",
        action="store_true",
        help="Generate a leaderboard submission from test predictions.",
    )

    return parser.parse_args()


def main():

    args = parse_args()

    if args.batch_size < 1 or args.threads < 1:
        raise ValueError("Batch size and threads must be positive.")

    if args.submission and args.split == "validation":
        raise ValueError(
            "Submission requires test_features or both."
        )

    if not args.checkpoint.is_file():
        raise FileNotFoundError(args.checkpoint)

    torch.set_num_threads(args.threads)

    device = resolve_device(args.device)

    model, scaler, checkpoint = load_checkpoint(
        args.checkpoint,
        device,
    )

    experiment_config = checkpoint["experiment_config"]

    output_dir = args.checkpoint.parent

    print("\nRestored GRU checkpoint")
    print("Checkpoint:", args.checkpoint)
    print("Device:", device)
    print("Experiment:", experiment_config["experiment"])
    print("Seed:", experiment_config["seed"])
    print("Best epoch:", checkpoint["epoch"])
    print("Parameters:", model.count_parameters())

    print(
        "Saved unclipped validation MAE:",
        checkpoint["validation_mae"],
    )

    if args.split in ("validation", "both"):

        val_loader = create_prediction_loader(
            "validation",
            scaler,
            experiment_config,
            args.batch_size,
        )

        val_predictions = predict_mph(
            model,
            val_loader,
            scaler,
            device,
        )

        validation_data = load_split("validation")

        if val_predictions.shape != validation_data["Y"].shape:
            raise ValueError("Incorrect validation prediction shape.")

        print("\nOfficial validation evaluation")

        metrics = evaluate_predictions(val_predictions)

        horizon_mae = compute_horizon_mae(
            val_predictions,
            validation_data["Y"],
            validation_data["valid_mask"],
        )

        print("\nHorizon-level MAE")

        for horizon, mae in horizon_mae.items():
            print(f"{horizon}: {mae:.4f} mph")

        prediction_path = output_dir / "validation_predictions.npy"

        np.save(prediction_path, val_predictions)

        results = {
            "experiment": experiment_config["experiment"],
            "seed": experiment_config["seed"],
            "best_epoch": checkpoint["epoch"],
            "unclipped_validation_mae": float(
                checkpoint["validation_mae"]
            ),
            "official_clipped_metrics": {
                key: float(value)
                for key, value in metrics.items()
            },
            "horizon_mae": horizon_mae,
            "prediction_shape": list(val_predictions.shape),
            "prediction_min": float(val_predictions.min()),
            "prediction_max": float(val_predictions.max()),
            "smoke_test": (
                experiment_config.get("max_train_batches")
                is not None
            ),
        }

        results_path = output_dir / "validation_metrics.json"

        with results_path.open("w", encoding="utf-8") as file:
            json.dump(results, file, indent=2)

        print("\nSaved:", prediction_path)
        print("Saved:", results_path)

    if args.split in ("test_features", "both"):

        test_loader = create_prediction_loader(
            "test_features",
            scaler,
            experiment_config,
            args.batch_size,
        )

        test_predictions = predict_mph(
            model,
            test_loader,
            scaler,
            device,
        )

        expected_shape = (
            len(test_loader.dataset),
            model.forecast_steps,
            model.num_sensors,
        )

        if test_predictions.shape != expected_shape:
            raise ValueError("Incorrect test prediction shape.")

        prediction_path = output_dir / "test_predictions.npy"

        np.save(prediction_path, test_predictions)

        print("\nTest prediction shape:", test_predictions.shape)
        print("Saved:", prediction_path)

        if args.submission:

            if experiment_config.get("max_train_batches") is not None:
                raise ValueError(
                    "Do not generate submissions from smoke-test models."
                )

            submission_path = output_dir / "submission.csv"

            build_submission(
                test_predictions,
                out_path=str(submission_path),
            )

            print("Saved:", submission_path)


if __name__ == "__main__":
    main()
