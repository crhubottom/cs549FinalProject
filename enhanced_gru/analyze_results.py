
"""
Analyze the controlled temporal-feature GRU ablation study.

Generates experiment summaries, multi-seed statistics,
forecast horizon comparisons, training curves, and
validation-based model selection.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


RESULTS_DIR = Path("enhanced_gru/results")
OUTPUT_DIR = RESULTS_DIR / "analysis"

EXPERIMENTS = ["standard", "tod", "dow", "enhanced"]
SEEDS = [42, 123, 999]

LABELS = {
    "standard": "Standard GRU",
    "tod": "GRU + TOD",
    "dow": "GRU + DOW",
    "enhanced": "GRU + TOD + DOW",
}

COLORS = {
    "standard": "#64748b",
    "tod": "#2563eb",
    "dow": "#ea580c",
    "enhanced": "#16a34a",
}

PERSISTENCE_MAE = 3.8694


def read_json(path):
    """Read a JSON artifact."""
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def load_results():
    """Load all full-training experiment results."""

    records = []
    horizon_records = []
    histories = {}

    for experiment in EXPERIMENTS:
        for seed in SEEDS:

            directory = (
                RESULTS_DIR / f"{experiment}_seed{seed}"
            )

            metrics = read_json(
                directory / "validation_metrics.json"
            )
            summary = read_json(
                directory / "summary.json"
            )

            if metrics["smoke_test"] or summary["smoke_test"]:
                raise ValueError(
                    f"Unexpected smoke test: {directory}"
                )

            for artifact in (metrics, summary):
                if (
                    artifact["experiment"] != experiment
                    or artifact["seed"] != seed
                ):
                    raise ValueError(
                        f"Experiment mismatch: {directory}"
                    )

            official = metrics["official_clipped_metrics"]

            if not np.isfinite(
                [official["MAE"],
                 official["RMSE"],
                 official["MAPE"]]
            ).all():
                raise ValueError(
                    f"Non-finite metrics: {directory}"
                )

            if metrics["prediction_shape"] != [428, 12, 207]:
                raise ValueError(
                    f"Unexpected prediction shape: {directory}"
                )

            if (
                metrics["prediction_min"] < 0
                or metrics["prediction_max"] > 70
            ):
                raise ValueError(
                    f"Invalid prediction range: {directory}"
                )

            if metrics["best_epoch"] != summary["best_epoch"]:
                raise ValueError(
                    f"Checkpoint epoch mismatch: {directory}"
                )

            records.append({
                "experiment": experiment,
                "seed": seed,
                "mae": official["MAE"],
                "rmse": official["RMSE"],
                "mape": official["MAPE"],
                "unclipped_mae": summary["best_validation_mae"],
                "best_epoch": summary["best_epoch"],
                "epochs_completed": summary["epochs_completed"],
                "training_seconds": summary["training_seconds"],
                "parameters": summary["trainable_parameters"],
                "checkpoint": (
                    directory / "best_model.pt"
                ).as_posix(),
            })

            horizon_values = []

            for horizon in range(1, 13):

                key = f"h{horizon:02d}"
                horizon_mae = metrics["horizon_mae"][key]

                if not np.isfinite(horizon_mae):
                    raise ValueError(
                        f"Invalid horizon metric: {directory}"
                    )

                horizon_values.append(horizon_mae)

                horizon_records.append({
                    "experiment": experiment,
                    "seed": seed,
                    "horizon": horizon,
                    "minutes": horizon * 5,
                    "mae": horizon_mae,
                })

            # The same sensor mask applies to every horizon.
            # Therefore, the mean horizon MAE should match
            # the official overall validation MAE.
            if not np.isclose(
                np.mean(horizon_values),
                official["MAE"],
                atol=1e-5,
                rtol=0,
            ):
                raise ValueError(
                    f"Horizon MAE mismatch: {directory}"
                )

            histories[(experiment, seed)] = pd.read_csv(
                directory / "history.csv"
            )

    results = pd.DataFrame(records)
    horizons = pd.DataFrame(horizon_records)

    if len(results) != 12:
        raise ValueError("Expected 12 experiments.")

    if len(horizons) != 144:
        raise ValueError("Expected 144 horizon records.")

    return results, horizons, histories


def summarize_results(results):
    """Calculate multi-seed statistics for each model."""

    summary = (
        results.groupby("experiment")
        .agg(
            runs=("mae", "count"),
            mae_mean=("mae", "mean"),
            mae_std=("mae", "std"),
            mae_min=("mae", "min"),
            mae_max=("mae", "max"),
            rmse_mean=("rmse", "mean"),
            rmse_std=("rmse", "std"),
            mape_mean=("mape", "mean"),
            mape_std=("mape", "std"),
            mean_best_epoch=("best_epoch", "mean"),
            mean_training_seconds=("training_seconds", "mean"),
            parameters=("parameters", "first"),
        )
        .reindex(EXPERIMENTS)
        .reset_index()
    )

    standard = summary.loc[
        summary["experiment"] == "standard"
    ].iloc[0]

    for metric in ["mae", "rmse", "mape"]:

        baseline = standard[f"{metric}_mean"]

        summary[f"{metric}_improvement_percent"] = (
            (baseline - summary[f"{metric}_mean"])
            / baseline
            * 100
        )

    summary["persistence_improvement_percent"] = (
        (PERSISTENCE_MAE - summary["mae_mean"])
        / PERSISTENCE_MAE
        * 100
    )

    summary["parameter_increase_percent"] = (
        (summary["parameters"] - standard["parameters"])
        / standard["parameters"]
        * 100
    )

    summary["mae_variability_reduction_percent"] = (
        (standard["mae_std"] - summary["mae_std"])
        / standard["mae_std"]
        * 100
    )

    return summary


def summarize_horizons(horizons):
    """Aggregate horizon-level MAE across random seeds."""

    summary = (
        horizons.groupby(
            ["experiment", "horizon", "minutes"]
        )
        .agg(
            mae_mean=("mae", "mean"),
            mae_std=("mae", "std"),
            runs=("mae", "count"),
        )
        .reset_index()
    )

    return summary


def select_best_model(results):
    """Select the lowest official validation MAE."""

    best = results.loc[results["mae"].idxmin()]

    selection = {
        "experiment": str(best["experiment"]),
        "model": LABELS[best["experiment"]],
        "seed": int(best["seed"]),
        "selection_metric": "official_validation_mae",
        "mae": float(best["mae"]),
        "rmse": float(best["rmse"]),
        "mape": float(best["mape"]),
        "best_epoch": int(best["best_epoch"]),
        "parameters": int(best["parameters"]),
        "checkpoint": str(best["checkpoint"]),
    }

    if not Path(selection["checkpoint"]).is_file():
        raise FileNotFoundError(selection["checkpoint"])

    return selection


def plot_model_comparison(summary):
    """Compare mean MAE, RMSE, and MAPE with error bars."""

    fig, axes = plt.subplots(
        1, 3, figsize=(14, 4.8)
    )

    metrics = [
        ("mae", "MAE (mph)"),
        ("rmse", "RMSE (mph)"),
        ("mape", "MAPE (%)"),
    ]

    positions = np.arange(len(EXPERIMENTS))

    for ax, (metric, ylabel) in zip(axes, metrics):

        means = summary[f"{metric}_mean"].to_numpy()
        stds = summary[f"{metric}_std"].to_numpy()

        for i, experiment in enumerate(EXPERIMENTS):

            ax.errorbar(
                positions[i],
                means[i],
                yerr=stds[i],
                fmt="o",
                markersize=7,
                capsize=5,
                color=COLORS[experiment],
                linewidth=1.8,
            )

        ax.set_xticks(positions)
        ax.set_xticklabels(
            ["Standard", "TOD", "DOW", "Both"],
            rotation=15,
        )

        ax.set_ylabel(ylabel)
        ax.set_title(ylabel.split(" ")[0])
        ax.grid(axis="y", alpha=0.25)

    fig.suptitle(
        "Temporal Feature Ablation: Mean ± Sample SD",
        fontsize=14,
        fontweight="bold",
    )

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "model_comparison.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)


def plot_horizon_comparison(horizon_summary):
    """Plot mean horizon MAE with variability bands."""

    fig, ax = plt.subplots(figsize=(9, 5.5))

    for experiment in EXPERIMENTS:

        data = horizon_summary[
            horizon_summary["experiment"] == experiment
        ].sort_values("horizon")

        minutes = data["minutes"].to_numpy()
        mean = data["mae_mean"].to_numpy()
        std = data["mae_std"].to_numpy()

        ax.plot(
            minutes,
            mean,
            marker="o",
            markersize=4,
            linewidth=1.8,
            label=LABELS[experiment],
            color=COLORS[experiment],
        )

        ax.fill_between(
            minutes,
            mean - std,
            mean + std,
            color=COLORS[experiment],
            alpha=0.08,
        )

    ax.set_xlabel("Forecast Horizon (minutes)")
    ax.set_ylabel("Mean Validation MAE (mph)")
    ax.set_title("Multi-Seed Forecast Horizon Comparison")
    ax.set_xticks(np.arange(5, 61, 5))
    ax.grid(alpha=0.25)
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "horizon_comparison.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)


def plot_training_curves(histories):
    """Compare validation learning curves for each seed."""

    fig, axes = plt.subplots(
        1, 3, figsize=(15, 4.8), sharey=True
    )

    for ax, seed in zip(axes, SEEDS):

        for experiment in EXPERIMENTS:

            history = histories[(experiment, seed)]

            ax.plot(
                history["epoch"],
                history["validation_mae"],
                marker="o",
                markersize=3,
                linewidth=1.6,
                label=LABELS[experiment],
                color=COLORS[experiment],
            )

            best = history.loc[
                history["validation_mae"].idxmin()
            ]

            ax.scatter(
                best["epoch"],
                best["validation_mae"],
                color=COLORS[experiment],
                marker="*",
                s=90,
                zorder=5,
            )

        ax.set_title(f"Seed {seed}")
        ax.set_xlabel("Epoch")
        ax.grid(alpha=0.25)

    axes[0].set_ylabel(
        "Unclipped Validation MAE (mph)"
    )

    axes[-1].legend(fontsize=8)

    fig.suptitle(
        "GRU Validation Learning Curves",
        fontsize=14,
        fontweight="bold",
    )

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "training_curves.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)


def main():
    """Run the complete ablation analysis."""

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("\nGRU Ablation Study Analysis")
    print("=" * 60)

    results, horizons, histories = load_results()

    print("Loaded experiments:", len(results))
    print("Loaded horizon records:", len(horizons))

    summary = summarize_results(results)
    horizon_summary = summarize_horizons(horizons)
    best_model = select_best_model(results)

    results.to_csv(
        OUTPUT_DIR / "ablation_results.csv",
        index=False,
    )

    summary.to_csv(
        OUTPUT_DIR / "ablation_summary.csv",
        index=False,
    )

    horizon_summary.to_csv(
        OUTPUT_DIR / "horizon_summary.csv",
        index=False,
    )

    with open(
        OUTPUT_DIR / "best_model.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(best_model, file, indent=2)

    plot_model_comparison(summary)
    plot_horizon_comparison(horizon_summary)
    plot_training_curves(histories)

    print("\nMulti-seed statistical summary")
    print("-" * 60)

    columns = [
        "experiment",
        "mae_mean",
        "mae_std",
        "rmse_mean",
        "mape_mean",
        "mae_improvement_percent",
    ]

    print(
        summary[columns].to_string(
            index=False,
            float_format=lambda value: f"{value:.6f}",
        )
    )

    print("\nMean horizon MAE")
    print("-" * 60)

    horizon_table = horizon_summary.pivot(
        index="minutes",
        columns="experiment",
        values="mae_mean",
    ).reindex(columns=EXPERIMENTS)

    print(horizon_table.round(6).to_string())

    print("\nBest model")
    print("-" * 60)
    print(json.dumps(best_model, indent=2))

    print("\nGenerated artifacts")
    print("-" * 60)

    for path in sorted(OUTPUT_DIR.iterdir()):
        if path.is_file():
            print(f"{path.name}: {path.stat().st_size:,} bytes")

    print("\nAnalysis completed successfully.")


if __name__ == "__main__":
    main()
