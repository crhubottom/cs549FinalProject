"""Standard GRU model for 207-sensor traffic speed forecasting."""

import torch
import torch.nn as nn


class StandardGRU(nn.Module):
    """Reads 12 past speed steps across 207 sensors and predicts the next 12."""

    def __init__(
        self,
        num_sensors: int = 207,
        hidden_size: int = 256,
        num_layers: int = 1,
        dropout: float = 0.0,
        horizon: int = 12,
    ):
        super().__init__()
        self.num_sensors = num_sensors
        self.horizon = horizon

        self.gru = nn.GRU(
            input_size=num_sensors,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.fc = nn.Linear(hidden_size, horizon * num_sensors)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, h_n = self.gru(x)
        out = self.fc(h_n[-1])
        return out.reshape(x.size(0), self.horizon, self.num_sensors)
