"""Downstream task: predict UCS from the imputed dataset with nine regressors."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import AdaBoostRegressor, RandomForestRegressor
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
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


def run_downstream(data: pd.DataFrame, cfg: dict, seed: int) -> dict:
    """Train the nine regressors. Returns metrics, fitted tuned XGBoost and the splits."""
    X_train, X_test, y_train, y_test = prepare(data, cfg, seed)
    importance = permutation_importance(X_train, X_test, y_train, y_test, seed)

    sk_models = {
        "Linear Regression": LinearRegression(),
        "Lasso Regression": Lasso(alpha=cfg["lasso_alpha"]),
        "Ridge Regression": Ridge(),
        "Decision Tree": DecisionTreeRegressor(random_state=seed),
        "Random Forest": RandomForestRegressor(random_state=seed),
        "AdaBoost": AdaBoostRegressor(random_state=seed),
        "XGBoost": XGBRegressor(random_state=seed),
    }
    rows, predictions = [], {}
    for name, model in sk_models.items():
        predictions[name] = model.fit(X_train, y_train).predict(X_test)
        rows.append(_scores(name, y_test, predictions[name]))
        log.info("%-18s RMSE %.4f  R2 %.4f", name, rows[-1]["rmse"], rows[-1]["r2"])

    predictions["Neural Network"], nn_history = train_mlp(X_train, y_train, X_test, cfg["neural_net"], seed)
    rows.append(_scores("Neural Network", y_test, predictions["Neural Network"]))

    params = dict(cfg["xgb_tuned_params"])
    if cfg["optuna"]["enabled"]:
        params = tune_xgb(X_train, y_train, cfg["optuna"]["n_trials"], seed)
        log.info("Optuna best params: %s", params)
    xgb_tuned = XGBRegressor(**params, random_state=seed).fit(X_train, y_train)
    predictions["XGBoost + Optuna"] = xgb_tuned.predict(X_test)
    rows.append(_scores("XGBoost + Optuna", y_test, predictions["XGBoost + Optuna"]))

    return {"metrics": pd.DataFrame(rows), "importance": importance, "nn_history": nn_history,
            "xgb_tuned": xgb_tuned, "xgb_params": params, "predictions": predictions,
            "X_test": X_test, "y_test": y_test}
