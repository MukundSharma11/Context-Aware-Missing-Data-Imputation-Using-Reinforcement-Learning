"""Downstream task: predict UCS from the imputed dataset with nine regressors.

The models are compared by repeated k-fold cross-validation (mean and standard deviation
over all folds). One seeded 80/20 split is kept for permutation importance and SHAP.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import AdaBoostRegressor, RandomForestRegressor
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import RepeatedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor
from torch import nn, optim
from torch.utils.data import DataLoader, TensorDataset, random_split
from xgboost import XGBRegressor

log = logging.getLogger(__name__)


class RegressionMLP(nn.Module):
    def __init__(self, input_dim: int, hidden_sizes=(128, 64, 16), dropout_rate: float = 0.2, seed: int = 42):
        super().__init__()
        h1, h2, h3 = hidden_sizes
        self.model = nn.Sequential(
            nn.Linear(input_dim, h1), nn.ReLU(), nn.Dropout(dropout_rate),
            nn.Linear(h1, h2), nn.ReLU(),
            nn.Linear(h2, h3), nn.ReLU(),
            nn.Linear(h3, 1),
        )
        generator = torch.Generator().manual_seed(seed)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(module.weight, nonlinearity="relu", generator=generator)
                nn.init.constant_(module.bias, 0)

    def forward(self, x):
        return self.model(x)


def prepare(data: pd.DataFrame, cfg: dict, seed: int):
    scaled = pd.DataFrame(StandardScaler().fit_transform(data), columns=data.columns)
    X, y = scaled.iloc[:, :-1], scaled.iloc[:, -1]
    return train_test_split(X, y, test_size=cfg["test_size"], random_state=seed)


def _scores(name, y_true, y_pred) -> dict:
    mse = mean_squared_error(y_true, y_pred)
    return {"model": name, "rmse": float(np.sqrt(mse)), "mse": float(mse),
            "mae": float(mean_absolute_error(y_true, y_pred)), "r2": float(r2_score(y_true, y_pred))}


def permutation_importance(X_train, X_test, y_train, y_test, seed: int) -> pd.DataFrame:
    """Drop in test R² when one feature is shuffled (Random Forest, one repeat)."""
    model = RandomForestRegressor(n_estimators=100, random_state=seed).fit(X_train, y_train)
    baseline = r2_score(y_test, model.predict(X_test))
    rows = []
    for i, col in enumerate(X_test.columns):
        X_perm = X_test.copy()
        X_perm.iloc[:, i] = np.random.permutation(X_perm.iloc[:, i].values)
        rows.append({"feature": col, "r2_drop": baseline - r2_score(y_test, model.predict(X_perm))})
    return pd.DataFrame(rows).sort_values("r2_drop", ascending=False).reset_index(drop=True)


def train_mlp(X_train, y_train, X_test, nn_cfg: dict, seed: int):
    model = RegressionMLP(X_train.shape[1], nn_cfg["hidden_sizes"], nn_cfg["dropout"], seed)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=nn_cfg["learning_rate"])

    dataset = TensorDataset(torch.tensor(X_train.values, dtype=torch.float32),
                            torch.tensor(y_train.values, dtype=torch.float32).view(-1, 1))
    generator = torch.Generator().manual_seed(seed)
    n_val = int(nn_cfg["val_fraction"] * len(dataset))
    train_ds, val_ds = random_split(dataset, [len(dataset) - n_val, n_val], generator=generator)
    train_loader = DataLoader(train_ds, batch_size=nn_cfg["batch_size"], shuffle=True, generator=generator)
    val_loader = DataLoader(val_ds, batch_size=nn_cfg["batch_size"], shuffle=False)

    history = []
    for epoch in range(nn_cfg["epochs"]):
        model.train()
        for xb, yb in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            val_loss = np.mean([criterion(model(xb), yb).item() for xb, yb in val_loader])
        history.append({"epoch": epoch + 1, "train_batch_loss": loss.item(), "val_loss": float(val_loss)})

    model.eval()
    with torch.no_grad():
        y_pred = model(torch.tensor(X_test.values, dtype=torch.float32)).numpy().ravel()
    return y_pred, pd.DataFrame(history)


def tune_xgb(X_train, y_train, n_trials: int, seed: int) -> dict:
    """Optuna TPE search on a validation split of the training set (seeded)."""
    import optuna

    X_tr, X_val, y_tr, y_val = train_test_split(X_train, y_train, test_size=0.2, random_state=seed)

    def objective(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 2000),
            "max_depth": trial.suggest_int("max_depth", 3, 15),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 0, 10),
            "reg_lambda": trial.suggest_float("reg_lambda", 0, 10),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 20),
            "gamma": trial.suggest_float("gamma", 0, 5),
        }
        pred = XGBRegressor(**params, random_state=seed).fit(X_tr, y_tr).predict(X_val)
        return float(np.sqrt(mean_squared_error(y_val, pred)))

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials)
    return study.best_params


def _sklearn_models(cfg: dict, xgb_params: dict, seed: int) -> dict:
    return {
        "Linear Regression": lambda: LinearRegression(),
        "Lasso Regression": lambda: Lasso(alpha=cfg["lasso_alpha"]),
        "Ridge Regression": lambda: Ridge(),
        "Decision Tree": lambda: DecisionTreeRegressor(random_state=seed),
        "Random Forest": lambda: RandomForestRegressor(random_state=seed),
        "AdaBoost": lambda: AdaBoostRegressor(random_state=seed),
        "XGBoost": lambda: XGBRegressor(random_state=seed),
        "XGBoost + Optuna": lambda: XGBRegressor(**xgb_params, random_state=seed),
    }


MODEL_ORDER = ["Linear Regression", "Lasso Regression", "Ridge Regression", "Decision Tree", "Random Forest",
               "AdaBoost", "XGBoost", "Neural Network", "XGBoost + Optuna"]


def cross_validate(data: pd.DataFrame, cfg: dict, xgb_params: dict, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Repeated k-fold CV of the nine models. Returns (per-fold scores, mean and SD per model)."""
    scaled = pd.DataFrame(StandardScaler().fit_transform(data), columns=data.columns)
    X, y = scaled.iloc[:, :-1], scaled.iloc[:, -1]
    cv = cfg["cv"]
    splitter = RepeatedKFold(n_splits=cv["n_splits"], n_repeats=cv["n_repeats"], random_state=seed)
    models = _sklearn_models(cfg, xgb_params, seed)
    rows = []
    for k, (train, test) in enumerate(splitter.split(X)):
        X_tr, X_te, y_tr, y_te = X.iloc[train], X.iloc[test], y.iloc[train], y.iloc[test]
        for name, make in models.items():
            rows.append({"fold": k, **_scores(name, y_te, make().fit(X_tr, y_tr).predict(X_te))})
        y_nn, _ = train_mlp(X_tr, y_tr, X_te, cfg["neural_net"], seed)
        rows.append({"fold": k, **_scores("Neural Network", y_te, y_nn)})
    folds = pd.DataFrame(rows)
    summary = (folds.groupby("model")[["rmse", "mse", "mae", "r2"]].agg(["mean", "std"])
               .reindex(MODEL_ORDER))
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    summary = summary.reset_index()
    for _, r in summary.iterrows():
        log.info("CV %-18s RMSE %.3f ± %.3f  R2 %.3f ± %.3f", r["model"], r["rmse_mean"], r["rmse_std"],
                 r["r2_mean"], r["r2_std"])
    return folds, summary


def run_downstream(data: pd.DataFrame, cfg: dict, seed: int) -> dict:
    """Fit the nine regressors on one seeded split (also used for SHAP) and, if
    ``cfg["cv"]`` is set, cross-validate them.

    Returns the hold-out scores, the CV scores (None without CV), the fitted tuned XGBoost and the split."""
    X_train, X_test, y_train, y_test = prepare(data, cfg, seed)
    importance = permutation_importance(X_train, X_test, y_train, y_test, seed)

    params = dict(cfg["xgb_tuned_params"])
    if cfg["optuna"]["enabled"]:
        params = tune_xgb(X_train, y_train, cfg["optuna"]["n_trials"], seed)
        log.info("Optuna best params: %s", params)
    cv_folds, cv_summary = cross_validate(data, cfg, params, seed) if cfg.get("cv") else (None, None)

    rows, predictions = [], {}
    for name, make in _sklearn_models(cfg, params, seed).items():
        model = make().fit(X_train, y_train)
        predictions[name] = model.predict(X_test)
        rows.append(_scores(name, y_test, predictions[name]))
        if name == "XGBoost + Optuna":
            xgb_tuned = model
    predictions["Neural Network"], nn_history = train_mlp(X_train, y_train, X_test, cfg["neural_net"], seed)
    rows.append(_scores("Neural Network", y_test, predictions["Neural Network"]))
    holdout = pd.DataFrame(rows).set_index("model").reindex(MODEL_ORDER).reset_index()

    return {"cv_summary": cv_summary, "cv_folds": cv_folds, "metrics": holdout, "importance": importance,
            "nn_history": nn_history, "xgb_tuned": xgb_tuned, "xgb_params": params,
            "predictions": predictions, "X_test": X_test, "y_test": y_test}
