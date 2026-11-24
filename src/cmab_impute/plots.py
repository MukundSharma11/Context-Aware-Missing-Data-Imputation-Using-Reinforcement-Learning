"""Figures for the paper. Every function writes one PNG and closes the figure."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from scipy.stats import levene, ttest_ind  # noqa: E402

DPI = 200


def _save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------- data

def missing_matrix(df: pd.DataFrame, title: str, path: Path) -> None:
    import missingno as msno

    ax = msno.matrix(df, figsize=(12, 5), fontsize=10, sparkline=False)
    ax.set_title(title)
    _save(ax.get_figure(), path)


def missing_counts(master: pd.DataFrame, sample: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, df, title in zip(axes, (master, sample), (f"(a) Master ({len(master)} records)",
                                                       f"(b) Sub-sample ({len(sample)} records)")):
        df.isna().sum().plot(kind="bar", color="teal", ax=ax)
        ax.set_title(title)
        ax.set_ylabel("Missing count")
        ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    _save(fig, path)


def distribution_tests(master: pd.DataFrame, sample: pd.DataFrame, path: Path) -> pd.DataFrame:
    """Levene (variance) and Welch t-test (mean) per column, plus a KDE grid."""
    cols = list(master.columns)
    n_rows = int(np.ceil(len(cols) / 4))
    fig, axes = plt.subplots(n_rows, 4, figsize=(18, 4 * n_rows))
    axes = axes.flatten()
    rows = []
    for ax, col in zip(axes, cols):
        a, b = master[col].dropna(), sample[col].dropna()
        lev_stat, lev_p = levene(a, b)
        t_stat, t_p = ttest_ind(a, b, equal_var=False)
        rows.append({"column": col, "levene_stat": lev_stat, "levene_p": lev_p,
                     "welch_t_stat": t_stat, "welch_t_p": t_p})
        sns.kdeplot(a, label="Master", fill=True, ax=ax)
        sns.kdeplot(b, label="Sub-sample", fill=True, ax=ax)
        ax.set_title(f"{col} (Welch p = {t_p:.4f})")
        ax.legend()
    for ax in axes[len(cols):]:
        fig.delaxes(ax)
    fig.tight_layout()
    _save(fig, path)
    return pd.DataFrame(rows)


def correlation_heatmaps(frames: dict[str, pd.DataFrame], path: Path) -> None:
    fig, axes = plt.subplots(1, len(frames), figsize=(8 * len(frames), 6.5))
    for ax, (title, df) in zip(np.atleast_1d(axes), frames.items()):
        sns.heatmap(df.dropna().corr(), annot=True, fmt=".2f", cmap="Blues", ax=ax, vmin=-1, vmax=1)
        ax.set_title(title)
    fig.tight_layout()
    _save(fig, path)


def pairplot(df: pd.DataFrame, path: Path) -> None:
    grid = sns.pairplot(df, corner=False, plot_kws={"s": 8, "alpha": 0.5})
    _save(grid.figure, path)


# --------------------------------------------------------------------- imputation

def imputation_comparison(summary: pd.DataFrame, path: Path) -> None:
    """Bar charts of pooled RMSE and R² per method (``summary`` from the pipeline)."""
    order = summary.sort_values("rmse_pooled", ascending=False)
    colors = ["#D62728" if m == "CMAB (ours)" else "#4C78A8" for m in order["method"]]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].barh(order["method"], order["rmse_pooled"], color=colors)
    axes[0].set_xlabel("RMSE on masked cells (standardised, lower is better)")
    axes[1].barh(order["method"], order["r2_pooled"], color=colors)
    axes[1].set_xlabel("R² on masked cells (higher is better)")
    axes[1].axvline(0, color="#555", lw=0.8)
    for ax, key in zip(axes, ("rmse_pooled", "r2_pooled")):
        for y, v in enumerate(order[key]):
            ax.text(v, y, f" {v:.3f}", va="center", fontsize=9)
    fig.tight_layout()
    _save(fig, path)


def actual_vs_imputed(truth: pd.DataFrame, imputed: pd.DataFrame, mask: pd.DataFrame, path: Path) -> None:
    cols = [c for c in truth.columns if mask[c].sum() > 0]
    n_rows = int(np.ceil(len(cols) / 4))
    fig, axes = plt.subplots(n_rows, 4, figsize=(18, 4 * n_rows))
    axes = axes.flatten()
    for ax, col in zip(axes, cols):
        t, p = truth.loc[mask[col], col], imputed.loc[mask[col], col]
        ax.scatter(t, p, alpha=0.6, color="teal", s=14)
        lo, hi = min(t.min(), p.min()), max(t.max(), p.max())
        ax.plot([lo, hi], [lo, hi], "r--", lw=1)
        ax.set_title(f"{col} (n = {mask[col].sum()})")
        ax.set_xlabel("True (standardised)")
        ax.set_ylabel("Imputed by CMAB")
    for ax in axes[len(cols):]:
        fig.delaxes(ax)
    fig.tight_layout()
    _save(fig, path)


def observed_vs_imputed(raw: pd.DataFrame, imputed: pd.DataFrame, path: Path) -> None:
    """KDE of observed values and of values filled in, per column (x clipped at the 99th pct)."""
    mask = raw.isna()
    cols = [c for c in raw.columns if mask[c].sum() > 1]
    n_rows = int(np.ceil(len(cols) / 4))
    fig, axes = plt.subplots(n_rows, 4, figsize=(18, 4 * n_rows))
    axes = axes.flatten()
    for ax, col in zip(axes, cols):
        obs, imp = raw[col].dropna(), imputed.loc[mask[col], col]
        sns.kdeplot(obs, label="Observed", fill=True, ax=ax, cut=0)
        sns.kdeplot(imp, label="Imputed", fill=True, ax=ax, cut=0)
        ax.set_xlim(right=np.percentile(obs, 99))
        ax.set_title(f"{col} (imputed n = {mask[col].sum()})")
        ax.legend()
    for ax in axes[len(cols):]:
        fig.delaxes(ax)
    fig.tight_layout()
    _save(fig, path)


def training_history(history: pd.DataFrame, title: str, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 4))
    for key in ("loss", "ranking_loss", "regret_loss"):
        axes[0].plot(history["episode"], history[key], marker="o", ms=3, label=key)
    axes[0].set_xlabel("Episode")
    axes[0].set_title(f"{title}: loss")
    axes[0].legend()
    arm_cols = [c for c in history.columns if c.startswith("n_") and c != "n_steps"]
    history.set_index("episode")[arm_cols].plot(kind="bar", stacked=True, ax=axes[1], width=0.85)
    axes[1].set_title(f"{title}: arms chosen per episode")
    axes[1].set_xlabel("Episode")
    fig.tight_layout()
    _save(fig, path)


# --------------------------------------------------------------------- downstream

def downstream_metrics(metrics: pd.DataFrame, path_bars: Path, path_heatmap: Path) -> None:
    """Scores on the hold-out split, or mean ± SD over the CV folds if ``metrics`` is a CV summary."""
    if "rmse_mean" not in metrics:
        metrics = metrics.rename(columns={k: f"{k}_mean" for k in ("rmse", "mse", "mae", "r2")})
        cv = False
    else:
        cv = True
    fig, axes = plt.subplots(1, 4, figsize=(24, 6))
    for ax, key, color in zip(axes, ("rmse", "mse", "mae", "r2"), ("#ff9999", "#66b3ff", "#99ff99", "#c3b1e1")):
        ax.bar(metrics["model"], metrics[f"{key}_mean"], yerr=metrics[f"{key}_std"] if cv else None,
               color=color, capsize=4)
        ax.set_title(f"{key.upper()} (mean ± SD over CV folds)" if cv else key.upper())
        ax.tick_params(axis="x", rotation=45)
        for label in ax.get_xticklabels():
            label.set_ha("right")
    fig.tight_layout()
    _save(fig, path_bars)

    means = metrics.set_index("model")[["rmse_mean", "mse_mean", "mae_mean", "r2_mean"]]
    means.columns = ["rmse", "mse", "mae", "r2"]
    fig, ax = plt.subplots(figsize=(10, 7))
    sns.heatmap(means, annot=True, cmap="coolwarm", linewidths=0.5, fmt=".3f", ax=ax)
    ax.set_title("Model performance on the imputed dataset" + (" (mean over CV folds)" if cv else ""))
    fig.tight_layout()
    _save(fig, path_heatmap)


def feature_importance(importance: pd.DataFrame, shap_mean: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].barh(importance["feature"], importance["r2_drop"], color="skyblue")
    axes[0].invert_yaxis()
    axes[0].set_title("(a) Permutation importance (drop in R²)")
    axes[1].barh(shap_mean["feature"], shap_mean["mean_abs_shap"], color="#D62728")
    axes[1].invert_yaxis()
    axes[1].set_title("(b) Mean |SHAP| of tuned XGBoost")
    fig.tight_layout()
    _save(fig, path)


def shap_figures(explanation, dependence_feature: str, out_dir: Path) -> None:
    import shap

    for name, draw in {
        "shap_beeswarm.png": lambda: shap.plots.beeswarm(explanation, show=False),
        "shap_bar.png": lambda: shap.plots.bar(explanation, show=False),
        "shap_waterfall_record0.png": lambda: shap.plots.waterfall(explanation[0], show=False),
        f"shap_dependence_{dependence_feature}.png":
            lambda: shap.plots.scatter(explanation[:, dependence_feature], color=explanation, show=False),
    }.items():
        plt.figure()
        draw()
        _save(plt.gcf(), out_dir / name)
    shap.plots.force(explanation[0], matplotlib=True, show=False)
    _save(plt.gcf(), out_dir / "shap_force_record0.png")
