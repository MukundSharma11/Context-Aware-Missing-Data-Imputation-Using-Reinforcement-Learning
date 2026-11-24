"""Training loop and greedy imputation for the contextual-bandit imputer."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import torch
from torch import optim

from .environment import N_ARMS, evaluate_all_arms, get_context, sample_size
from .imputers import ARM_NAMES, impute_cell
from .loss import CombinedBanditLoss
from .model import ContextualBanditModel

log = logging.getLogger(__name__)


@dataclass
class TrainingHistory:
    rows: list[dict] = field(default_factory=list)

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows)


class CMABImputer:
    """Contextual multi-armed bandit that picks an imputer arm for every missing cell.

    Call :meth:`fit` on a frame whose observed cells serve as self-supervised
    training targets, then :meth:`transform` to fill the real gaps greedily.
    The ``RandomState`` created in ``__init__`` is shared by both calls, so the
    order of calls matters for exact reproduction.
    """

    def __init__(self, cfg: dict, arms_cfg: dict, seed: int):
        self.cfg = cfg
        self.arms_cfg = arms_cfg
        self.seed = seed
        self.fill = cfg.get("missing_feature_fill", "own_column_mean")
        self.model = ContextualBanditModel(cfg["context_dim"], N_ARMS, cfg["hidden_sizes"],
                                           cfg["dropout"], seed=seed,
                                           dropout_layers=cfg.get("dropout_layers", "first"))
        self.optimizer = optim.Adam(self.model.parameters(), lr=cfg["learning_rate"],
                                    weight_decay=cfg["weight_decay"])
        self.criterion = CombinedBanditLoss(cfg["loss_margin"], cfg["loss_alpha"], cfg["loss_beta"],
                                            ranking_pairs=cfg.get("ranking_pairs", "all"))
        self.scheduler = optim.lr_scheduler.StepLR(self.optimizer, step_size=cfg["lr_step_size"],
                                                   gamma=cfg["lr_gamma"])
        self.rng = np.random.RandomState(seed)
        self.history = TrainingHistory()

    def _greedy_arm(self, context: np.ndarray) -> int:
        self.model.eval()
        with torch.no_grad():
            q = self.model(torch.FloatTensor(context).unsqueeze(0))
        return int(torch.argmax(q[0]).item())

    def fit(self, df: pd.DataFrame) -> "CMABImputer":
        """Train on ``df``: each step hides one observed cell, scores all arms on it,
        picks an arm epsilon-greedily and writes that arm's estimate back (dynamic update)."""
        c = self.cfg
        rng = self.rng
        epsilon = c["epsilon_start"]
        n_episodes = c["n_episodes"]
        positions = [(i, j) for i in range(len(df)) for j in range(df.shape[1])
                     if not pd.isnull(df.iloc[i, j])]

        for episode in range(n_episodes):
            counts = [0] * N_ARMS
            contexts, all_rewards = [], []
            rng.shuffle(positions)
            n_steps = sample_size(episode, n_episodes, len(positions),
                                  c["sample_sizes"], c["phase_boundaries"])
            episode_df = df.copy()

            for _ in range(n_steps):
                if not positions:
                    break
                row, col = positions[rng.choice(len(positions))]
                true_value = df.iloc[row, col]
                temp_df = episode_df.copy()
                temp_df.iloc[row, col] = np.nan

                context = get_context(temp_df, row, col, self.fill)
                rewards, predictions = evaluate_all_arms(temp_df, row, col, true_value, self.arms_cfg)

                explore = rng.random() < epsilon
                random_arm = rng.randint(0, N_ARMS)
                arm = random_arm if explore else self._greedy_arm(context)
                counts[arm] += 1

                contexts.append(context)
                all_rewards.append(rewards)
                # The chosen arm's estimate was already computed (fits are seeded and
                # deterministic), so it is reused instead of refitting.
                if predictions[arm] is not None:
                    episode_df.iloc[row, col] = predictions[arm]
                positions.remove((row, col))

            losses = (np.nan, np.nan, np.nan)
            if contexts:
                self.model.train()
                x = torch.FloatTensor(np.array(contexts))
                r = torch.zeros(len(contexts), N_ARMS)
                for b, arm_rewards in enumerate(all_rewards):
                    for a in range(N_ARMS):
                        r[b, a] = arm_rewards[a]
                for _ in range(c["opt_steps_per_episode"]):
                    loss, ranking, regret = self.criterion(self.model(x), r)
                    if not torch.is_tensor(loss):  # no violated pairs and zero regret
                        break
                    self.optimizer.zero_grad()
                    loss.backward()
                    if c.get("grad_clip_max_norm"):
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=c["grad_clip_max_norm"])
                    self.optimizer.step()
                    losses = tuple(float(v) for v in (loss, ranking, regret))

            self.history.rows.append({
                "episode": episode, "epsilon": epsilon, "n_steps": len(contexts),
                "lr": self.optimizer.param_groups[0]["lr"],
                "loss": losses[0], "ranking_loss": losses[1], "regret_loss": losses[2],
                **{f"n_{name}": counts[a] for a, name in enumerate(ARM_NAMES)},
            })
            log.info("episode %2d | eps %.3f | steps %3d | loss %.4f | arms %s",
                     episode, epsilon, len(contexts), losses[0], counts)
            epsilon *= c["epsilon_decay"]
            self.scheduler.step()
        return self

    def transform(self, df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Fill every gap of ``df`` greedily, in shuffled order, updating the frame after
        each cell. Returns the imputed frame and a per-cell log of chosen arms."""
        out = df.copy()
        missing = [(i, j) for i in range(len(df)) for j in range(df.shape[1]) if pd.isnull(df.iloc[i, j])]
        self.rng.shuffle(missing)
        records = []
        for order, (row, col) in enumerate(missing):
            arm = self._greedy_arm(get_context(out, row, col, self.fill))
            try:
                value = impute_cell(out, row, col, arm, self.arms_cfg)
            except Exception as exc:  # pragma: no cover - defensive, mirrors the original
                log.warning("Arm %s failed on (%d, %d), using column mean: %s", ARM_NAMES[arm], row, col, exc)
                col_data = out.iloc[:, col].dropna()
                value = col_data.mean() if len(col_data) > 0 else 0.0
            out.iloc[row, col] = value
            records.append({"order": order, "row": row, "column": df.columns[col],
                            "arm": ARM_NAMES[arm], "value_scaled": value})
            if (order + 1) % 50 == 0:
                log.info("imputed %d / %d cells", order + 1, len(missing))
        return out, pd.DataFrame(records)

    def save(self, path) -> None:
        torch.save({"state_dict": self.model.state_dict(), "config": self.cfg}, path)
