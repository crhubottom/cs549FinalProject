
"""Temporal feature engineering for the enhanced GRU model."""

import numpy as np
import pandas as pd


def build_temporal_features(
    timestamps: np.ndarray,
    history_steps: int = 12,
    interval_minutes: int = 5,
    use_time_of_day: bool = True,
    use_day_of_week: bool = True,
) -> np.ndarray:
    """Generate temporal features for each historical time step.

    Assumes each timestamp represents the last historical observation.

    Returns:
        Array with shape (num_samples, history_steps, num_features).
    """

    timestamps = np.asarray(timestamps, dtype="datetime64[ns]")

    if timestamps.ndim != 1 or np.isnat(timestamps).any():
        raise ValueError("Expected valid one-dimensional timestamps.")

    if history_steps < 1 or interval_minutes < 1:
        raise ValueError("History steps and interval must be positive.")

    num_samples = len(timestamps)

    # Reconstruct historical timestamps from each forecast origin.
    offsets = (
        np.arange(history_steps - 1, -1, -1)
        * np.timedelta64(interval_minutes, "m")
    )

    history_timestamps = timestamps[:, None] - offsets[None, :]

    # Flatten timestamps for vectorized feature extraction.
    dates = pd.DatetimeIndex(history_timestamps.reshape(-1))

    features = []

    # Encode time of day using cyclical sine and cosine features.
    if use_time_of_day:
        minutes = (
            dates.hour.to_numpy() * 60
            + dates.minute.to_numpy()
        )

        angle = 2 * np.pi * minutes / 1440

        features.append(np.sin(angle)[:, None])
        features.append(np.cos(angle)[:, None])

    # Encode day of week: Monday=0, Sunday=6.
    if use_day_of_week:
        weekdays = dates.dayofweek.to_numpy()

        weekday_one_hot = np.eye(
            7, dtype=np.float32
        )[weekdays]

        features.append(weekday_one_hot)

    # Support the standard GRU without temporal features.
    if not features:
        return np.empty(
            (num_samples, history_steps, 0),
            dtype=np.float32,
        )

    temporal_features = np.concatenate(features, axis=1)

    return temporal_features.reshape(
        num_samples, history_steps, -1
    ).astype(np.float32)
