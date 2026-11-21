"""Bandit environment: context (state), reward, arm evaluation and progressive sampling."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from .imputers import ARM_NAMES, make_imputer

log = logging.getLogger(__name__)
N_ARMS = len(ARM_NAMES)


def get_context(df: pd.DataFrame, row: int, col: int, missing_feature_fill: str = "target_column_mean") -> np.ndarray:
    """Context vector for cell (row, col), computed from the current state of ``df``.

    Layout: ``[row feature values..., target-column mean, std, missing ratio]``,
    i.e. ``n_features + 3`` values (10 for the MICP data).

    ``missing_feature_fill`` controls how gaps in the row are filled:

    * ``"target_column_mean"`` (used for the reported results): every gap in the row
      gets the mean of the column being imputed.
    * ``"own_column_mean"``: every gap gets the mean of its own column, as written in
      the method description of the paper.
    """
    n_features = df.shape[1]
    context = np.zeros(n_features + 3)
    row_values = df.iloc[row, :].values
    col_data = df.iloc[:, col].dropna()

    for i, val in enumerate(row_values):
        if not pd.isna(val):
            context[i] = val
        elif missing_feature_fill == "own_column_mean":
            own = df.iloc[:, i].dropna()
            context[i] = own.mean() if len(own) > 0 else 0.5
        else:
            context[i] = col_data.mean() if len(col_data) > 0 else 0.5

    if len(col_data) > 0:
        context[n_features:] = [col_data.mean(), col_data.std(), df.iloc[:, col].isnull().mean()]
    else:
        context[n_features:] = [0.5, 0, 1.0]
    return context


def reward(true_value: float, imputed_value: float) -> float:
    """Negative absolute error: R_a = -|x_true - x_hat_a|."""
    return -abs(imputed_value - true_value)


def evaluate_all_arms(df: pd.DataFrame, row: int, col: int, true_value: float,
                      arms_cfg: dict) -> tuple[list[float], list[float | None]]:
    """Fit every arm on ``df`` and score its estimate of cell (row, col).

    A failing arm gets reward 0.0 and prediction ``None`` (the original run did the same).
    """
    rewards, predictions = [], []
    for arm, name in enumerate(ARM_NAMES):
        try:
            out = make_imputer(name, arms_cfg).fit_transform(df)
            pred = float(np.asarray(out)[row, col])
            rewards.append(reward(true_value, pred))
            predictions.append(pred)
        except Exception as exc:  # pragma: no cover - defensive, mirrors the original
            log.warning("Arm %s failed on cell (%d, %d): %s", name, row, col, exc)
            rewards.append(0.0)
            predictions.append(None)
    return rewards, predictions


def sample_size(episode: int, n_episodes: int, available: int,
                sizes=(100, 50, 20), boundaries=(0.2, 0.6)) -> int:
    """Progressive sampling: many cells while exploring, fewer while refining."""
    progress = episode / n_episodes
    if progress < boundaries[0]:
        return min(sizes[0], available)
    if progress < boundaries[1]:
        return min(sizes[1], available)
    return min(sizes[2], available)
