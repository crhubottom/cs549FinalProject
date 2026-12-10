
"""Traffic speed preprocessing for GRU forecasting."""

import numpy as np


class TrafficScaler:
    """Normalize traffic speeds using training statistics."""

    def __init__(self, mode: str = "global"):

        if mode not in ("global", "per_sensor"):
            raise ValueError(
                "Mode must be 'global' or 'per_sensor'."
            )

        self.mode = mode
        self.mean = None
        self.std = None

    def fit(self, X: np.ndarray):
        """Calculate statistics from finite training inputs."""

        X = np.asarray(X, dtype=np.float32)

        if X.ndim != 3:
            raise ValueError(
                "Expected shape (samples, steps, sensors)."
            )

        if X.size == 0:
            raise ValueError("Training data cannot be empty.")

        # Treat non-finite observations as missing.
        X_safe = np.where(np.isfinite(X), X, np.nan)

        # Global or sensor-specific statistics.
        axis = None if self.mode == "global" else (0, 1)

        if np.any(np.isfinite(X_safe).sum(axis=axis) == 0):
            raise ValueError(
                "No finite observations available for scaling."
            )

        mean = np.nanmean(
            X_safe, axis=axis, dtype=np.float64
        )

        std = np.nanstd(
            X_safe, axis=axis, dtype=np.float64
        )

        # Prevent division by zero.
        std = np.where(std < 1e-8, 1.0, std)

        self.mean = np.asarray(mean, dtype=np.float32)
        self.std = np.asarray(std, dtype=np.float32)

        return self

    def _check_fitted(self):
        """Ensure that training statistics are available."""

        if self.mean is None or self.std is None:
            raise RuntimeError(
                "Scaler must be fitted before use."
            )

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Normalize inputs and replace missing values."""

        self._check_fitted()

        X = np.asarray(X, dtype=np.float32)

        normalized = (X - self.mean) / self.std

        # Normalized zero represents the training mean.
        normalized = np.where(
            np.isfinite(normalized),
            normalized,
            0.0,
        )

        return normalized.astype(np.float32, copy=False)

    def inverse_transform(self, X: np.ndarray) -> np.ndarray:
        """Convert normalized predictions back to mph."""

        self._check_fitted()

        X = np.asarray(X, dtype=np.float32)

        return (X * self.std + self.mean).astype(
            np.float32, copy=False
        )

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        """Fit training statistics and normalize inputs."""

        return self.fit(X).transform(X)
