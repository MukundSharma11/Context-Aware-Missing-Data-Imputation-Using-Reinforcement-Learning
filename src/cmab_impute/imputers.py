"""The three imputer arms (KNN, iterative Random Forest, iterative XGBoost) and the
statistical baselines."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer
from xgboost import XGBRegressor

ARM_NAMES = ("KNN", "RF", "XGB")


def make_imputer(name: str, arms_cfg: dict):
    """Return a fresh, unfitted imputer. ``name`` is an arm name or a baseline name."""
    if name in ("Mean", "Median"):
        return SimpleImputer(strategy=name.lower())
    if name == "Mode":
        return SimpleImputer(strategy="most_frequent")
    if name == "KNN":
        return KNNImputer(n_neighbors=arms_cfg["knn"]["n_neighbors"])
    if name == "RF":
        c = arms_cfg["rf"]
        est = RandomForestRegressor(n_estimators=c["n_estimators"], max_depth=c["max_depth"],
                                    max_features=c["max_features"], random_state=c["random_state"],
                                    n_jobs=c.get("n_jobs"))
        return IterativeImputer(estimator=est, random_state=c["random_state"], max_iter=c["imputer_max_iter"])
    if name == "XGB":
        c = arms_cfg["xgb"]
        est = XGBRegressor(n_estimators=c["n_estimators"], max_depth=c["max_depth"],
                           learning_rate=c["learning_rate"], subsample=c["subsample"],
                           colsample_bytree=c["colsample_bytree"], random_state=c["random_state"])
        return IterativeImputer(estimator=est, random_state=c["random_state"], max_iter=c["imputer_max_iter"])
    raise ValueError(f"Unknown imputer: {name}")


def impute_frame(df: pd.DataFrame, name: str, arms_cfg: dict) -> pd.DataFrame:
    """Impute every gap of ``df`` with one method."""
    out = make_imputer(name, arms_cfg).fit_transform(df)
    return pd.DataFrame(out, columns=df.columns, index=df.index)


def impute_cell(df: pd.DataFrame, row: int, col: int, arm: int, arms_cfg: dict) -> float:
    """Fit arm ``arm`` on the current state of ``df`` and return its estimate for cell (row, col).

    Other gaps in ``df`` are filled internally by the imputer but are not written back.
    """
    out = make_imputer(ARM_NAMES[arm], arms_cfg).fit_transform(df)
    return float(np.asarray(out)[row, col])
