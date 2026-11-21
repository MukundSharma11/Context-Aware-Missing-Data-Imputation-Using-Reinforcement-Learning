"""Figures for the paper. Every function writes one PNG and closes the figure."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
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
    fig, axes = plt.subplots(1, 4, figsize=(24, 6))
    for ax, key, color in zip(axes, ("rmse", "mse", "mae", "r2"), ("#ff9999", "#66b3ff", "#99ff99", "#c3b1e1")):
        sns.barplot(x="model", y=key, data=metrics, color=color, ax=ax)
        ax.set_title(key.upper())
        ax.tick_params(axis="x", rotation=45)
        for label in ax.get_xticklabels():
            label.set_ha("right")
    fig.tight_layout()
    _save(fig, path_bars)

    fig, ax = plt.subplots(figsize=(10, 7))
    sns.heatmap(metrics.set_index("model"), annot=True, cmap="coolwarm", linewidths=0.5, fmt=".3f", ax=ax)
    ax.set_title("Model performance on the imputed dataset")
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


# ---------------------------------------------------------------- hyperparameters

def hyperparameter_parallel_coordinates(grid: pd.DataFrame, path: Path) -> None:
    """Parallel-coordinates plot of the tuning grid (one line per configuration).

    ``grid`` has one row per run; numeric columns are drawn on a linear scale,
    string columns as ordered categories. Empty cells mean "no value recorded".
    """
    runs = list(grid["run"])
    best = grid.loc[grid["rmse_mean_of_columns"].idxmin(), "run"]
    palette = ["#9DBBDD", "#F6C58E", "#9FD39A", "#8ED1CF", "#C3B1E1", "#F2A7C3"]
    colors = {r: ("#D62728" if r == best else palette[k % len(palette)]) for k, r in enumerate(runs)}
    axes_spec = [  # (column, label, group)
        ("hidden_sizes", "MLP hidden widths\n(fc1/fc2)", 0), ("dropout", "Dropout", 0),
        ("learning_rate", "Learning rate", 0), ("weight_decay", "Weight decay", 0),
        ("lr_scheduler", "LR scheduler\n(StepLR step /\ngamma)", 0),
        ("grad_clip_max_norm", "Gradient clipping\n(max norm)", 0),
        ("opt_steps_per_episode", "Optimization\nsteps per\nepisode", 1),
        ("n_episodes", "Number of\nepisodes", 1), ("epsilon_start", "Bandit initial\nepsilon", 1),
        ("epsilon_decay", "Epsilon decay", 1), ("sample_sizes", "Sample sizes\n(explore/learn/\nrefine)", 1),
        ("loss_margin", "Loss margin", 2), ("loss_alpha_beta", "Loss alpha / beta\n(ranking/regret)", 2),
        ("rmse_mean_of_columns", "Overall RMSE\n(lower is better)", 3),
    ]
    groups = {0: "Network and optimizer parameters", 1: "Bandit training-loop parameters",
              2: "Loss function parameters", 3: "Result"}
    group_colors = {0: "#1f4e79", 1: "#7f3b08", 2: "#2e7d32", 3: "#333333"}

    def positions(series: pd.Series):
        vals = [None if pd.isna(v) or v == "" else v for v in series]
        valid = [v for v in vals if v is not None]
        if all(isinstance(v, (int, float, np.number)) for v in valid):
            lo, hi = min(valid), max(valid)
            f = lambda v: 0.5 if hi == lo else (v - lo) / (hi - lo)  # noqa: E731
            ticks = {f"{v:g}": f(v) for v in sorted(set(valid))}
        else:
            cats = sorted(set(map(str, valid)), key=lambda s: [float(x) for x in s.replace(" ", "").split("/")])
            m = dict(zip(cats, np.linspace(0, 1, len(cats))))
            f = lambda v: m[str(v)]  # noqa: E731
            ticks = m
        return [None if v is None else f(v) for v in vals], ticks

    fig, ax = plt.subplots(figsize=(20, 8.5))
    n_ax = len(axes_spec)
    Y = {r: [] for r in runs}
    jitter = 0.02
    for i, (col, label, _) in enumerate(axes_spec):
        ys, ticks = positions(grid[col])
        for r, y in zip(runs, ys):
            Y[r].append(y)
        ax.plot([i, i], [0, 1], color="#333", lw=1.6, zorder=1)
        if i < n_ax - 1:
            for txt, ypos in ticks.items():
                ax.text(i - 0.08, ypos, txt, ha="right", va="center", fontsize=9, fontweight="bold",
                        zorder=10, bbox=dict(fc="white", ec="none", pad=0.8, alpha=0.9))
        ax.text(i, -0.20, label, ha="center", va="top", fontsize=9.5, fontweight="bold")
        if any(y is None for y in ys):
            for k, (r, y) in enumerate(zip(runs, ys)):
                if y is None:
                    ax.scatter(i + (k - (len(runs) - 1) / 2) * 0.07, -0.07, marker="x", s=45, color=colors[r])
            ax.text(i, -0.12, "No value (x)", ha="center", va="top", fontsize=8, fontweight="bold", color="#555")

    for r in [r for r in runs if r != best] + [best]:
        off = (runs.index(r) - (len(runs) - 1) / 2) * jitter
        lw, z = (3.0, 5) if r == best else (1.5, 3)
        valid = [i for i, y in enumerate(Y[r]) if y is not None]
        for a, b in zip(valid[:-1], valid[1:]):
            t = np.linspace(0, 1, 60)
            xs, ys = a + (b - a) * t, (Y[r][a] + off) + (Y[r][b] - Y[r][a]) * t * t * (3 - 2 * t)
            ax.plot(xs, ys, color=colors[r], lw=lw, ls=(0, (1.5, 2.5)) if b - a > 1 else "-", zorder=z)
        ax.scatter(valid, [Y[r][i] + off for i in valid], s=30 if r == best else 16, color=colors[r], zorder=z + 1)

    # Run labels at the RMSE axis, pushed apart so they don't overlap.
    end_y = {r: Y[r][-1] + (runs.index(r) - (len(runs) - 1) / 2) * jitter for r in runs}
    label_y, prev = {}, None
    for r in sorted(runs, key=end_y.get):
        label_y[r] = end_y[r] if prev is None else max(end_y[r], label_y[prev] + 0.05)
        prev = r
    shift = np.mean(list(label_y.values())) - np.mean(list(end_y.values()))
    for r in runs:
        rmse = grid.loc[grid["run"] == r, "rmse_mean_of_columns"].iloc[0]
        ax.plot([n_ax - 1, n_ax - 1 + 0.35], [end_y[r], label_y[r] - shift], color=colors[r], lw=1.0, zorder=2)
        ax.text(n_ax - 1 + 0.4, label_y[r] - shift, f"{r}  {rmse:g}", color=colors[r], va="center",
                fontsize=11 if r == best else 9.5, fontweight="bold")

    for g, text in groups.items():
        idx = [i for i, (_, _, gg) in enumerate(axes_spec) if gg == g]
        x0, x1 = min(idx), max(idx)
        ax.plot([x0 - 0.35, x1 + 0.35], [-0.36, -0.36], color=group_colors[g], lw=2.5)
        ax.text((x0 + x1) / 2, -0.385, text, ha="center", va="top", fontsize=11, fontweight="bold",
                color=group_colors[g])
    ax.legend(handles=[Line2D([0], [0], color=colors[r], lw=3 if r == best else 1.8, label=r) for r in runs]
              + [Line2D([0], [0], color="gray", lw=1.8, ls=(0, (1.5, 2.5)), label="skips a missing value")],
              loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=len(runs) + 1, frameon=False)
    ax.set_xlim(-0.8, n_ax + 0.9)
    ax.set_ylim(-0.58, 1.12)
    ax.axis("off")
    fig.tight_layout()
    _save(fig, path)
