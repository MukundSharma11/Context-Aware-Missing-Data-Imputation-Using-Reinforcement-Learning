"""Parallel-coordinates figure of the CMAB hyperparameter search (Fig. 4 of the paper).

The plotting code is the last code cell of archive/notebooks/cmab_hyperparameter_grid.ipynb,
wrapped in a function. Three values of the optimal run changed: gradient clipping (0.3)
and optimisation steps per episode (3), which the cell left as None although they were
used, and the RMSE, now that of the final run (0.549 instead of 0.574). The same values are tabulated in results/hyperparameter_grid.csv
(Table 1 of the paper).

    python scripts/plot_hyperparameter_grid.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D


def plot_hyperparameter_grid(path: str | Path = "cmab_parallel_coordinates.png") -> None:
    # ----------------------------------------------------------------------
    # DATA (None = no value recorded)
    # Axis order: Network+optimizer (6) | Bandit training loop (5) | Loss (2) | RMSE
    # ----------------------------------------------------------------------
    runs = ["2A", "2C", "4R1", "7A", "8", "Optimal"]
    OPT = "Optimal"
    colors = {"2A": "#9DBBDD",        # light blue
              "2C": "#F6C58E",        # light orange
              "4R1": "#9FD39A",       # light green
              "7A": "#8ED1CF",        # light teal
              "8": "#C3B1E1",         # light purple
              "Optimal": "#D62728"}   # red (optimal)

    params = [
        # --- Network and optimizer ---
        ("MLP hidden widths\n(fc1/fc2)", ["64/32", "32/16", "32/16", "32/16", "32/16", "32/16"], "cat"),
        ("Dropout", [0.6, 0.4, 0.4, 0.6, 0.6, 0.3], "num"),
        ("Learning rate", [0.0003, 0.0005, 0.0007, 0.0005, 0.0005, 0.0005], "num"),
        ("Weight decay", [0.001, 0.0005, 0.0002, 0.0005, 0.0005, 0.0001], "num"),
        ("LR scheduler\n(StepLR step /\ngamma)", [None, None, "6 / 0.85", "4 / 0.8", "4 / 0.8", "8 / 0.8"], "cat"),
        # Optimal: 0.3 and 3 steps were used (configs/final.yaml); the original cell had None.
        ("Gradient clipping\n(max norm)", [None, 0.5, 0.8, 0.3, 0.3, 0.3], "num"),
        # --- Bandit training loop ---
        ("Optimization \nsteps per \nepisode", [3, 3, 3, 2, 1, 3], "num"),
        ("Number of\nepisodes", [6, 12, 15, 15, 15, 30], "num"),
        ("Bandit initial\nepsilon", [0.5, 0.6, 0.6, 0.8, 0.8, 0.95], "num"),
        ("Epsilon decay", [0.99, 0.97, 0.97, 0.98, 0.98, 0.98], "num"),
        ("Sample sizes\n(explore/learn/\nrefine)",
         ["40/20/10", "50/30/15", "50/30/15", "50/30/15", "50/30/15", "100/50/20"], "cat"),
        # --- Loss function ---
        ("Loss margin", [0.05, 0.1, 0.07, 0.15, 0.15, 0.5], "num"),
        ("Loss alpha / beta\n(ranking/regret)",
         ["0.8/0.2", "0.9/0.1", "0.93/0.07", "0.75/0.25", "0.75/0.25", "0.5/0.5"], "cat"),
        # --- Result ---
        # Optimal: RMSE of the final run (results/final); the tuning run of the original notebook gave 0.574.
    ("Overall RMSE\n(lower is better)", [0.689,0.681,0.693,0.675,0.687,0.549], "num"),
    ]

    # Category order on "cat" axes (drawn bottom -> top)
    cat_order = {
        "MLP hidden widths\n(fc1/fc2)": ["32/16", "64/32"],
        "LR scheduler\n(StepLR step /\ngamma)": ["4 / 0.8", "6 / 0.85", "8 / 0.8"],
        "Sample sizes\n(explore/learn/\nrefine)": ["40/20/10", "50/30/15", "100/50/20"],
        "Loss alpha / beta\n(ranking/regret)": ["0.5/0.5", "0.75/0.25", "0.8/0.2", "0.9/0.1", "0.93/0.07"],
    }

    groups = [
        (0, 5,   "Network and optimizer parameters", "#1f4e79"),
        (6, 10,  "Bandit training-loop parameters",  "#7f3b08"),
        (11, 12, "Loss function parameters",         "#2e7d32"),
        (13, 13, "Result",                           "#333333"),
    ]

    # ----------------------------------------------------------------------
    # STYLE KNOBS
    # ----------------------------------------------------------------------
    JITTER = 0.02
    LW_LIGHT = 1.5
    LW_BEST = 3.0
    TICK_FS = 9.5
    LABEL_FS = 9.5
    MIN_TICK_GAP = 0.035     # value labels closer than this get moved to the other side of the axis

    # ----------------------------------------------------------------------
    # HELPERS
    # ----------------------------------------------------------------------
    def fmt(v):
        return f"{v:g}" if isinstance(v, (int, float)) else str(v)

    def axis_positions(label, values, kind):
        valid = [v for v in values if v is not None]
        if kind == "num":
            lo, hi = min(valid), max(valid)
            f = lambda v: 0.5 if hi == lo else (v - lo) / (hi - lo)  # noqa: E731
            ticks = {fmt(v): f(v) for v in sorted(set(valid))}
        else:
            cats = cat_order[label]
            m = dict(zip(cats, np.linspace(0, 1, len(cats))))
            f = lambda v: m[v]  # noqa: E731
            ticks = {c: m[c] for c in cats if c in set(valid)}
        return [None if v is None else f(v) for v in values], ticks

    def smooth_curve(x0, y0, x1, y1, n=60):
        t = np.linspace(0, 1, n)
        s = t * t * (3 - 2 * t)
        return x0 + (x1 - x0) * t, y0 + (y1 - y0) * s

    # ----------------------------------------------------------------------
    # PLOT
    # ----------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(20, 8.5))
    n_ax = len(params)
    Y = {}

    for i, (label, vals, kind) in enumerate(params):
        ys, ticks = axis_positions(label, vals, kind)
        for r, y in zip(runs, ys):
            Y.setdefault(r, []).append(y)
        ax.plot([i, i], [0, 1], color="#333", lw=1.6, zorder=1)

        if i < n_ax - 1:   # value labels (RMSE axis gets run labels instead, see below)
            last = {"L": -9, "R": -9}
            for txt, ypos in sorted(ticks.items(), key=lambda kv: kv[1]):
                side = "L" if ypos - last["L"] >= MIN_TICK_GAP else ("R" if ypos - last["R"] >= MIN_TICK_GAP else "L")
                last[side] = ypos
                ax.text(i - 0.08 if side == "L" else i + 0.08, ypos, txt,
                        ha="right" if side == "L" else "left", va="center",
                        fontsize=TICK_FS, fontweight="bold", color="#111", zorder=10,
                        bbox=dict(fc="white", ec="none", pad=0.8, alpha=0.9))

        ax.text(i, -0.20, label, ha="center", va="top", fontsize=LABEL_FS, fontweight="bold")
        for k, (r, y) in enumerate(zip(runs, ys)):
            if y is None:
                ax.scatter(i + (k - (len(runs) - 1) / 2) * 0.07, -0.07, marker="x", s=45,
                           color=colors[r], zorder=6)
        if any(y is None for y in ys):
            ax.text(i, -0.12, "No value (x)", ha="center", va="top", fontsize=8,
                    fontweight="bold", color="#555")

    # draw light runs first, optimal run last so it sits on top
    draw_order = [r for r in runs if r != OPT] + [OPT]
    for r in draw_order:
        k = runs.index(r)
        off = (k - (len(runs) - 1) / 2) * JITTER
        best = r == OPT
        lw = LW_BEST if best else LW_LIGHT
        z = 5 if best else 3
        valid = [i for i, y in enumerate(Y[r]) if y is not None]
        for a, b in zip(valid[:-1], valid[1:]):
            xs, ys = smooth_curve(a, Y[r][a] + off, b, Y[r][b] + off)
            gap = b - a > 1                                # skipped a missing parameter
            ax.plot(xs, ys, color=colors[r], lw=lw, alpha=1.0 if best else 0.95,
                    ls=(0, (1.5, 2.5)) if gap else "-", zorder=z)
        ax.scatter(valid, [Y[r][i] + off for i in valid],
                   s=30 if best else 16, color=colors[r], zorder=z + 1)

    # run labels with RMSE at the right end, spaced so they don't overlap
    rmse_raw = {r: Y[r][-1] + (runs.index(r) - (len(runs) - 1) / 2) * JITTER for r in runs}
    order = sorted(runs, key=lambda r: rmse_raw[r])
    adj = {}
    prev = None
    for r in order:
        adj[r] = rmse_raw[r] if prev is None else max(rmse_raw[r], adj[prev] + 0.05)
        prev = r
    shift = np.mean(list(adj.values())) - np.mean(list(rmse_raw.values()))
    for r in runs:
        y_lab = adj[r] - shift
        rm = dict(zip(runs, params[-1][1]))[r]
        ax.plot([n_ax - 1, n_ax - 1 + 0.35], [rmse_raw[r], y_lab], color=colors[r], lw=1.0, zorder=2)
        ax.text(n_ax - 1 + 0.4, y_lab, f"{r}  {rm:g}", color=colors[r], va="center",
                fontsize=11 if r == OPT else 9.5, fontweight="bold")

    # group brackets
    for x0, x1, text, c in groups:
        yl = -0.36
        ax.plot([x0 - 0.35, x1 + 0.35], [yl, yl], color=c, lw=2.5, solid_capstyle="butt")
        for xe in (x0 - 0.35, x1 + 0.35):
            ax.plot([xe, xe], [yl, yl + 0.025], color=c, lw=2.5)
        ax.text((x0 + x1) / 2, yl - 0.025, text, ha="center", va="top",
                fontsize=11, fontweight="bold", color=c)

    ax.legend(handles=[Line2D([0], [0], color=colors[r], lw=3 if r == OPT else 1.8, label=r) for r in runs] +
              [Line2D([0], [0], color="gray", lw=1.8, ls=(0, (1.5, 2.5)), label="skips a missing value")],
              loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=7, frameon=False,
              prop={"weight": "bold", "size": 9.5})

    ax.set_xlim(-0.8, n_ax + 0.9)
    ax.set_ylim(-0.58, 1.12)
    ax.axis("off")
    plt.tight_layout()
    plt.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
