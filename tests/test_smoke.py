"""Fast checks of the building blocks and a tiny end-to-end run."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from cmab_impute.config import load_config
from cmab_impute.environment import get_context, reward
from cmab_impute.loss import CombinedBanditLoss
from cmab_impute.metrics import masked_metrics

ROOT = Path(__file__).resolve().parents[1]


def test_context_layout():
    df = pd.DataFrame({"a": [1.0, np.nan, 3.0], "b": [4.0, 5.0, np.nan]})
    ctx = get_context(df, 1, 1, "target_column_mean")
    assert ctx.shape == (5,)
    assert ctx[0] == pytest.approx(df["b"].mean())          # gap filled with target-column mean
    assert ctx[2:].tolist() == pytest.approx([4.5, df["b"].std(), 1 / 3])
    ctx_own = get_context(df, 1, 1, "own_column_mean")
    assert ctx_own[0] == pytest.approx(df["a"].mean())


def test_reward_is_negative_absolute_error():
    assert reward(1.0, 1.5) == pytest.approx(-0.5)
    assert reward(2.0, 2.0) == 0.0


def test_loss_penalises_wrong_ordering():
    loss_fn = CombinedBanditLoss(margin=0.5, alpha=0.5, beta=0.5)
    rewards = torch.tensor([[0.0, -1.0, -2.0]])
    good = loss_fn(torch.tensor([[2.0, 1.0, 0.0]]), rewards)[0]
    bad = loss_fn(torch.tensor([[0.0, 1.0, 2.0]]), rewards)[0]
    assert float(good) == 0.0
    assert float(bad) > 0.0


def test_ranking_pairs_all_penalises_pairs_inside_margin():
    rewards = torch.tensor([[0.0, -1.0, -2.0]])
    q = torch.tensor([[0.2, 0.1, 0.0]])   # right order, but gaps smaller than the margin
    _, rank_violated, _ = CombinedBanditLoss(0.5, ranking_pairs="violated")(q, rewards)
    _, rank_all, _ = CombinedBanditLoss(0.5, ranking_pairs="all")(q, rewards)
    assert float(rank_violated) == 0.0
    # pairs (0,1), (1,2), (0,2): hinges 0.4, 0.4, 0.3 -> mean 11/30
    assert abs(float(rank_all) - 11 / 30) < 1e-6


def test_masked_metrics_perfect_imputation():
    truth = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0], "b": [0.5, 1.5, 2.5, 3.5]})
    mask = pd.DataFrame({"a": [True, True, False, False], "b": [False, True, True, False]})
    per_col, summary = masked_metrics(truth, truth, mask)
    assert summary["rmse_pooled"] == 0.0
    assert summary["n_masked"] == 4
    assert list(per_col["column"]) == ["a", "b"]


@pytest.mark.slow
def test_pipeline_end_to_end(tmp_path):
    from cmab_impute.pipeline import run

    os.chdir(ROOT)
    cfg = load_config(ROOT / "configs" / "smoke.yaml")
    cfg["output_dir"] = str(tmp_path)
    result = run(cfg)
    assert np.isfinite(result["cmab_benchmark"]["rmse_pooled"])
    imputed = pd.read_csv(tmp_path / "data" / "micp_imputed_cmab.csv")
    assert not imputed.isna().any().any()
    assert (tmp_path / "downstream" / "model_metrics.csv").exists()
    assert (tmp_path / "downstream" / "model_metrics_cv.csv").exists()
    assert json.loads((tmp_path / "summary.json").read_text())["downstream_best"] is not None

    # Rebuilding from the saved imputation log reproduces the run exactly.
    metrics = pd.read_csv(tmp_path / "downstream" / "model_metrics_cv.csv")
    run(cfg, reuse_imputation=True)
    pd.testing.assert_frame_equal(pd.read_csv(tmp_path / "data" / "micp_imputed_cmab.csv"), imputed)
    pd.testing.assert_frame_equal(pd.read_csv(tmp_path / "downstream" / "model_metrics_cv.csv"), metrics)
