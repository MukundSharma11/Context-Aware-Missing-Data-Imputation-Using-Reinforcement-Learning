"""Imputation metrics on artificially masked cells."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score, root_mean_squared_error


def masked_metrics(truth: pd.DataFrame, imputed: pd.DataFrame, mask: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Score ``imputed`` against ``truth`` on the cells where ``mask`` is True.

    Returns a per-column table and a summary with two aggregations:

    * ``rmse_pooled`` / ``r2_pooled``: all masked cells pooled together.
    * ``rmse_mean_of_columns`` / ``r2_mean_of_columns``: unweighted mean of the
      per-column scores.
    """
    rows = []
    for col in truth.columns:
        m = mask[col]
        if m.sum() == 0:
            continue
        t, p = truth.loc[m, col], imputed.loc[m, col]
        rows.append({"column": col, "n_masked": int(m.sum()),
                     "rmse": root_mean_squared_error(t, p), "r2": r2_score(t, p)})
    per_column = pd.DataFrame(rows)

    t_flat = truth[mask].values.flatten()
    p_flat = imputed[mask].values.flatten()
    valid = pd.notna(t_flat)
    summary = {
        "n_masked": int(valid.sum()),
        "rmse_pooled": float(root_mean_squared_error(t_flat[valid], p_flat[valid])),
        "r2_pooled": float(r2_score(t_flat[valid], p_flat[valid])),
        "rmse_mean_of_columns": float(np.mean(per_column["rmse"])),
        "r2_mean_of_columns": float(np.mean(per_column["r2"])),
    }
    return per_column, summary
