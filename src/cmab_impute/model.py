"""Q-network that maps a context vector to one Q-value per imputer arm."""

from __future__ import annotations

import torch
from torch import nn


class ContextualBanditModel(nn.Module):
    """Two hidden ReLU layers with He initialisation.

    As in the original run, dropout is applied after the first hidden layer only.
    """

    def __init__(self, context_dim: int, n_arms: int, hidden_sizes=(32, 16),
                 dropout_rate: float = 0.3, seed: int = 42):
        super().__init__()
        h1, h2 = hidden_sizes
        self.fc1 = nn.Linear(context_dim, h1)
        self.fc2 = nn.Linear(h1, h2)
        self.fc3 = nn.Linear(h2, n_arms)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout_rate)
        self._initialize_weights(seed)

    def _initialize_weights(self, seed: int) -> None:
        generator = torch.Generator().manual_seed(seed)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(module.weight, nonlinearity="relu", generator=generator)
                nn.init.constant_(module.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.dropout(self.relu(self.fc1(x)))
        x = self.relu(self.fc2(x))
        return self.fc3(x)
