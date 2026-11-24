"""Combined ranking + regret loss used to train the Q-network."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class CombinedBanditLoss(nn.Module):
    """``alpha * L_rank + beta * L_regret``.

    * Ranking: add ``max(0, margin + Q_j - Q_i)`` for arm pairs (i, j) with
      ``R_i > R_j`` and average over the pairs counted. With ``ranking_pairs="all"``
      (Eq. 3 of the paper) every such pair is counted. With ``"violated"``, what the
      original notebook did, only pairs whose Q-values are in the wrong order
      (``Q_j > Q_i``) are counted.
    * Regret: ``mean_b max(0, Q[b, argmax Q] - Q[b, argmax R])``.

    The explicit loops keep the floating-point summation order of the original
    notebook, so its results can be reproduced exactly (configs/ablations/). The batch is at most 100 contexts x 3 arms.
    """

    def __init__(self, margin: float = 0.5, alpha: float = 0.5, beta: float = 0.5,
                 ranking_pairs: str = "all"):
        super().__init__()
        if ranking_pairs not in ("violated", "all"):
            raise ValueError(f"ranking_pairs must be 'violated' or 'all', got {ranking_pairs!r}")
        self.violated_only = ranking_pairs == "violated"
        self.margin = margin
        self.alpha = alpha
        self.beta = beta

    def pairwise_ranking_loss(self, q_values: torch.Tensor, rewards: torch.Tensor) -> torch.Tensor:
        batch_size, n_arms = q_values.shape
        total = 0.0
        n_pairs = 0
        for b in range(batch_size):
            for i in range(n_arms):
                for j in range(n_arms):
                    if rewards[b, i] > rewards[b, j] and (
                            not self.violated_only or q_values[b, j] > q_values[b, i]):
                        total += F.relu(self.margin + q_values[b, j] - q_values[b, i])
                        n_pairs += 1
        return total / max(n_pairs, 1)

    def regret_loss(self, q_values: torch.Tensor, rewards: torch.Tensor) -> torch.Tensor:
        batch_size = q_values.size(0)
        total = 0.0
        for b in range(batch_size):
            chosen = torch.argmax(q_values[b]).item()
            best = torch.argmax(rewards[b])
            total += F.relu(q_values[b, chosen] - q_values[b, best])
        return total / batch_size

    def forward(self, q_values: torch.Tensor, rewards: torch.Tensor):
        ranking = self.pairwise_ranking_loss(q_values, rewards)
        regret = self.regret_loss(q_values, rewards)
        return self.alpha * ranking + self.beta * regret, ranking, regret
