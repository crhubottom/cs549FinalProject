
"""Configurable GRU model for multi-horizon traffic forecasting."""

import torch
import torch.nn as nn


class TrafficGRU(nn.Module):
    """Joint-sensor GRU for direct multi-horizon forecasting."""

    def __init__(
        self,
        input_size: int = 216,
        hidden_size: int = 128,
        num_layers: int = 2,
        num_sensors: int = 207,
        history_steps: int = 12,
        forecast_steps: int = 12,
        dropout: float = 0.1,
    ):
        super().__init__()

        # Validate model configuration.
        dimensions = (
            input_size,
            hidden_size,
            num_layers,
            num_sensors,
            history_steps,
            forecast_steps,
        )

        if any(value < 1 for value in dimensions):
            raise ValueError(
                "Model dimensions must be positive."
            )

        if not 0.0 <= dropout < 1.0:
            raise ValueError(
                "Dropout must be in the range [0, 1)."
            )

        # Store model configuration.
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.num_sensors = num_sensors
        self.history_steps = history_steps
        self.forecast_steps = forecast_steps
        self.dropout = dropout

        # Recurrent layers learn temporal dependencies.
        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=False,
        )

        # Predict all future horizons simultaneously.
        self.output_layer = nn.Linear(
            hidden_size,
            forecast_steps * num_sensors,
        )

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        """Generate multi-horizon traffic predictions.

        Input shape:
            (B, history_steps, input_size)

        Output shape:
            (B, forecast_steps, num_sensors)
        """

        if X.ndim != 3:
            raise ValueError(
                "Input must have shape (B, T, F)."
            )

        if X.shape[1] != self.history_steps:
            raise ValueError(
                f"Expected {self.history_steps} "
                f"historical steps, received {X.shape[1]}."
            )

        if X.shape[2] != self.input_size:
            raise ValueError(
                f"Expected {self.input_size} "
                f"input features, received {X.shape[2]}."
            )

        # Process the historical sequence.
        _, hidden = self.gru(X)

        # Select the final hidden state of the last layer.
        final_hidden = hidden[-1]

        # Map hidden features to future traffic speeds.
        predictions = self.output_layer(final_hidden)

        # Restore the forecasting dimensions.
        predictions = predictions.reshape(
            X.shape[0],
            self.forecast_steps,
            self.num_sensors,
        )

        return predictions

    def count_parameters(self) -> int:
        """Return the number of trainable parameters."""

        return sum(
            parameter.numel()
            for parameter in self.parameters()
            if parameter.requires_grad
        )
