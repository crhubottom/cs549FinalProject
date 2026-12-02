
"""Masked loss functions for traffic forecasting."""

import torch


def masked_mae(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    valid_mask: torch.Tensor,
    scale=None,
) -> torch.Tensor:
    """Calculate MAE using only valid forecasting targets.

    Parameters
    ----------
    predictions : Tensor
        Predicted values with shape (B, H, S).

    targets : Tensor
        Actual values with shape (B, H, S).

    valid_mask : Tensor
        Boolean validity mask with shape (B, S).

    scale : optional
        Global or per-sensor standard deviation used
        to convert normalized errors back to mph.

    Returns
    -------
    Tensor
        Scalar masked mean absolute error.
    """

    if predictions.ndim != 3:
        raise ValueError(
            "Predictions must have shape (B, H, S)."
        )

    if predictions.shape != targets.shape:
        raise ValueError(
            "Predictions and targets must have matching shapes."
        )

    batch_size, horizon, num_sensors = predictions.shape

    if valid_mask.shape != (batch_size, num_sensors):
        raise ValueError(
            "Validity mask must have shape (B, S)."
        )

    if valid_mask.dtype != torch.bool:
        raise ValueError(
            "Validity mask must have boolean dtype."
        )

    # Expand sensor validity across forecast horizons.
    mask = valid_mask.unsqueeze(1).expand_as(predictions)

    # Select valid values before calculating errors.
    valid_predictions = predictions[mask]
    valid_targets = targets[mask]

    # Return a differentiable zero for an empty mask.
    if valid_predictions.numel() == 0:
        return valid_predictions.sum()

    if not torch.isfinite(valid_predictions).all():
        raise ValueError(
            "Non-finite values in valid predictions."
        )

    if not torch.isfinite(valid_targets).all():
        raise ValueError(
            "Non-finite values in valid targets."
        )

    # Calculate absolute errors for valid entries.
    errors = torch.abs(
        valid_predictions - valid_targets
    )

    # Optionally convert normalized errors to mph.
    if scale is not None:

        scale = torch.as_tensor(
            scale,
            dtype=predictions.dtype,
            device=predictions.device,
        )

        if not torch.isfinite(scale).all():
            raise ValueError("Scale must be finite.")

        if torch.any(scale <= 0):
            raise ValueError("Scale must be positive.")

        if scale.ndim == 0:

            # Global normalization.
            errors = errors * scale

        elif scale.shape == (num_sensors,):

            # Per-sensor normalization.
            expanded_scale = scale.view(
                1, 1, num_sensors
            ).expand_as(predictions)

            errors = errors * expanded_scale[mask]

        else:
            raise ValueError(
                "Scale must be scalar or have shape (S,)."
            )

    return errors.mean()
