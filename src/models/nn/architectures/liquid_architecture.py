import torch
import torch.nn as nn


class LiquidArchitecture(nn.Module):
    """
    Liquid State Machine (reservoir computing) for EEG classification.
    Uses a fixed random reservoir with a trainable readout layer.
    Input: (batch, times, channels) — via LSTMAdapter
    """

    def __init__(
        self,
        n_channels: int,
        n_classes: int,
        reservoir_size: int = 256,
        spectral_radius: float = 0.9,
        input_scaling: float = 0.1,
        dropout: float = 0.3,
        leaking_rate: float = 0.3,
    ):
        super().__init__()
        self.reservoir_size = reservoir_size
        self.leaking_rate   = leaking_rate
        self.dropout        = nn.Dropout(dropout)

        W_in:  torch.Tensor = torch.randn(reservoir_size, n_channels) * input_scaling
        W_res: torch.Tensor = torch.randn(reservoir_size, reservoir_size)
        eigenvalues:         torch.Tensor = torch.linalg.eigvals(W_res).abs()
        W_res = W_res / (eigenvalues.max() / spectral_radius)

        self.register_buffer('W_in',  W_in)
        self.register_buffer('W_res', W_res)

        self.classifier = nn.Linear(reservoir_size, n_classes)

    def _run_reservoir(self, x: torch.Tensor) -> torch.Tensor:
        """
        Runs the fixed reservoir over the time dimension.
        Returns the final hidden state.
        Shape: (batch, reservoir_size)
        """
        batch_size, n_times, _ = x.shape
        h: torch.Tensor = torch.zeros(batch_size, self.reservoir_size, device=x.device)

        for t in range(n_times):
            x_t:   torch.Tensor = x[:, t, :]
            pre:   torch.Tensor = x_t @ self.W_in.T + h @ self.W_res.T
            h_new: torch.Tensor = torch.tanh(pre)
            h = (1 - self.leaking_rate) * h + self.leaking_rate * h_new

        return h  # (batch, reservoir_size)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        Intermediate features from the reservoir — dropout applied.
        Shape: (batch, reservoir_size)
        """
        return self.dropout(self._run_reservoir(x))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Full forward pass — reservoir + classifier head.
        Shape: (batch, n_classes)
        """
        return self.classifier(self.extract_features(x))
