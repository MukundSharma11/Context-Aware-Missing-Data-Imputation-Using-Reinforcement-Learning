"""End-to-end pipeline: data -> baselines -> CMAB benchmark -> CMAB on the master
dataset -> downstream UCS models -> figures. Stages run in a fixed order because
the CMAB stages share PyTorch's global RNG stream, exactly as in the original run."""

from __future__ import annotations

import json
import logging
import platform
import time
import warnings
from importlib import metadata
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.exceptions import ConvergenceWarning

from . import plots
from .agent import CMABImputer
from .data import build_benchmark, load_raw
from .downstream import run_downstream
from .imputers import ARM_NAMES, impute_frame
from .metrics import masked_metrics
from .seed import set_seed

log = logging.getLogger("cmab_impute")
PACKAGES = ["numpy", "pandas", "scipy", "scikit-learn", "xgboost", "torch", "matplotlib",
            "seaborn", "missingno", "shap", "optuna", "openpyxl", "PyYAML"]


def _setup_logging(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s", "%H:%M:%S")
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    for handler in (logging.StreamHandler(), logging.FileHandler(out / "run.log", mode="w")):
        handler.setFormatter(fmt)
        root.addHandler(handler)
    for noisy in ("matplotlib", "PIL", "shap"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def _environment() -> dict:
    versions = {}
    for pkg in PACKAGES:
        try:
            versions[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            versions[pkg] = None
    return {"python": platform.python_version(), "platform": platform.platform(),
            "processor": platform.processor(), "packages": versions}


def _missing_vs_imputed(raw: pd.DataFrame, imputed: pd.DataFrame) -> pd.DataFrame:
    """Table 1 of the paper: observed vs imputed statistics per column."""
    rows = []
    for col in raw.columns:
        mask = raw[col].isna()
        obs, imp = raw[col].dropna(), imputed.loc[mask, col]
        rows.append({"column": col, "n_missing": int(mask.sum()), "pct_missing": 100 * mask.mean(),
                     "observed_mean": obs.mean(), "observed_std": obs.std(),
                     "observed_min": obs.min(), "observed_max": obs.max(),
                     "imputed_mean": imp.mean(), "imputed_std": imp.std(),
                     "imputed_min": imp.min(), "imputed_max": imp.max(),
                     "imputed_n_unique": imp.nunique()})
    return pd.DataFrame(rows)


def run(cfg: dict, skip_downstream: bool = False) -> dict:
    out = Path(cfg["output_dir"])
    dirs = {k: out / k for k in ("imputation", "downstream", "data", "checkpoints", "figures")}
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    _setup_logging(out)
    # IterativeImputer runs 1-2 rounds by design; its convergence warning is expected.
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    with open(out / "config_used.yaml", "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    env = _environment()
    timings: dict[str, float] = {}
    seed = cfg["seed"]
    set_seed(seed)

    # ------------------------------------------------------------------ data
    t0 = time.time()
    raw = load_raw(cfg)
    bench = build_benchmark(raw, cfg)
    raw = bench.master
    mask = bench.incomplete.isna()
    log.info("master %s, %d gaps | benchmark %s, %d masked cells",
             raw.shape, int(raw.isna().sum().sum()), bench.complete.shape, int(mask.sum().sum()))
    bench.complete.to_csv(dirs["data"] / "benchmark_ground_truth.csv", index=False)
    bench.incomplete.to_csv(dirs["data"] / "benchmark_masked.csv", index=False)
    dist_tests = plots.distribution_tests(raw, bench.incomplete, dirs["figures"] / "distribution_master_vs_subsample.png")
    dist_tests.to_csv(dirs["imputation"] / "distribution_tests.csv", index=False)
    plots.missing_matrix(raw, f"Missing-data matrix (master, {len(raw)} records)", dirs["figures"] / "missing_matrix_master.png")
    plots.missing_counts(raw, bench.incomplete, dirs["figures"] / "missing_counts.png")
    timings["data"] = time.time() - t0

    # ------------------------------------------------------------- baselines
    t0 = time.time()
    summary_rows, per_column = [], []
    for name in cfg["baselines"]:
        imputed = impute_frame(bench.incomplete_scaled, name, cfg["arms"])
        cols, summ = masked_metrics(bench.complete_scaled, imputed, mask)
        summary_rows.append({"method": name, **summ})
        per_column.append(cols.assign(method=name))
        log.info("baseline %-6s pooled RMSE %.4f | mean-of-columns RMSE %.4f",
                 name, summ["rmse_pooled"], summ["rmse_mean_of_columns"])
    timings["baselines"] = time.time() - t0

    # ------------------------------------------------- CMAB on the benchmark
    t0 = time.time()
    log.info("Training CMAB on the benchmark (%d episodes)", cfg["cmab"]["n_episodes"])
    cmab_bench = CMABImputer(cfg["cmab"], cfg["arms"], seed).fit(bench.incomplete_scaled)
    bench_imputed, bench_log = cmab_bench.transform(bench.incomplete_scaled)
    cols, summ = masked_metrics(bench.complete_scaled, bench_imputed, mask)
    summary_rows.append({"method": "CMAB (ours)", **summ})
    per_column.append(cols.assign(method="CMAB (ours)"))
    log.info("CMAB pooled RMSE %.4f | mean-of-columns RMSE %.4f",
             summ["rmse_pooled"], summ["rmse_mean_of_columns"])
    cmab_bench.history.to_frame().to_csv(dirs["imputation"] / "cmab_training_history_benchmark.csv", index=False)
    bench_log.to_csv(dirs["imputation"] / "cmab_imputation_log_benchmark.csv", index=False)
    cmab_bench.save(dirs["checkpoints"] / "cmab_benchmark.pt")
    bench_imputed.to_csv(dirs["data"] / "benchmark_imputed_cmab_scaled.csv", index=False)
    timings["cmab_benchmark"] = time.time() - t0

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(dirs["imputation"] / "benchmark_summary.csv", index=False)
    pd.concat(per_column)[["method", "column", "n_masked", "rmse", "r2"]].to_csv(
        dirs["imputation"] / "benchmark_per_column.csv", index=False)
    strategy_mix = (bench_log["arm"].value_counts().reindex(ARM_NAMES, fill_value=0)
                    .rename_axis("arm").reset_index(name="count"))
    strategy_mix["percent"] = 100 * strategy_mix["count"] / strategy_mix["count"].sum()
    strategy_mix.to_csv(dirs["imputation"] / "cmab_strategy_mix_benchmark.csv", index=False)
    plots.imputation_comparison(summary, dirs["figures"] / "imputation_rmse_r2_comparison.png")
    plots.actual_vs_imputed(bench.complete_scaled, bench_imputed, mask, dirs["figures"] / "cmab_actual_vs_imputed.png")
    plots.training_history(cmab_bench.history.to_frame(), "Benchmark", dirs["figures"] / "cmab_training_benchmark.png")

    # ----------------------------------------- CMAB on the master dataset
    # No re-seeding here: the master model continues the global torch RNG stream.
    t0 = time.time()
    log.info("Training CMAB on the master dataset and imputing its %d gaps", int(raw.isna().sum().sum()))
    cmab_master = CMABImputer(cfg["cmab"], cfg["arms"], seed).fit(bench.master_scaled)
    master_imputed_scaled, master_log = cmab_master.transform(bench.master_scaled)
    master_imputed = pd.DataFrame(bench.master_scaler.inverse_transform(master_imputed_scaled), columns=raw.columns)
    master_imputed.to_csv(dirs["data"] / "micp_imputed_cmab.csv", index=False)
    cmab_master.history.to_frame().to_csv(dirs["imputation"] / "cmab_training_history_master.csv", index=False)
    master_log.to_csv(dirs["imputation"] / "cmab_imputation_log_master.csv", index=False)
    cmab_master.save(dirs["checkpoints"] / "cmab_master.pt")
    table1 = _missing_vs_imputed(raw, master_imputed)
    table1.to_csv(dirs["imputation"] / "missing_vs_imputed_summary.csv", index=False)
    plots.observed_vs_imputed(raw, master_imputed, dirs["figures"] / "observed_vs_imputed_distributions.png")
    plots.training_history(cmab_master.history.to_frame(), "Master", dirs["figures"] / "cmab_training_master.png")
    plots.correlation_heatmaps({"(a) Master": raw, "(b) Sub-sample": bench.incomplete, "(c) Modelling dataset": master_imputed},
                               dirs["figures"] / "correlation_matrices.png")
    timings["cmab_master"] = time.time() - t0

    reference_check = None
    ref_path = Path(cfg["data"]["raw_path"]).parent.parent / "reference" / "micp_imputed_cmab_notebook.xlsx"
    if ref_path.exists() and not cfg["data"].get("max_rows_per_split"):
        ref = pd.read_excel(ref_path)
        diff = (master_imputed - ref[master_imputed.columns]).abs() / raw.std()
        reference_check = {"reference_file": str(ref_path),
                           "max_abs_diff_in_column_std": float(diff.max().max()),
                           "n_cells_differing_gt_1e-6_std": int((diff > 1e-6).sum().sum())}
        log.info("Imputed dataset vs original notebook output: %s", reference_check)

    # ------------------------------------------------------------ downstream
    downstream_summary = None
    if not skip_downstream:
        t0 = time.time()
        set_seed(seed)
        ds = run_downstream(master_imputed, cfg["downstream"], seed)
        ds["metrics"].to_csv(dirs["downstream"] / "model_metrics.csv", index=False)
        ds["importance"].to_csv(dirs["downstream"] / "permutation_importance.csv", index=False)
        ds["nn_history"].to_csv(dirs["downstream"] / "neural_net_training_history.csv", index=False)
        with open(dirs["downstream"] / "xgb_tuned_params.json", "w") as f:
            json.dump(ds["xgb_params"], f, indent=2)
        ds["xgb_tuned"].save_model(dirs["checkpoints"] / "xgb_tuned_ucs.json")

        import shap
        explanation = shap.Explainer(ds["xgb_tuned"])(ds["X_test"])
        shap_mean = (pd.DataFrame({"feature": ds["X_test"].columns,
                                   "mean_abs_shap": np.abs(explanation.values).mean(axis=0)})
                     .sort_values("mean_abs_shap", ascending=False).reset_index(drop=True))
        shap_mean["share_pct"] = 100 * shap_mean["mean_abs_shap"] / shap_mean["mean_abs_shap"].sum()
        shap_mean.to_csv(dirs["downstream"] / "shap_mean_abs.csv", index=False)
        plots.downstream_metrics(ds["metrics"], dirs["figures"] / "downstream_metrics_bars.png",
                                 dirs["figures"] / "downstream_metrics_heatmap.png")
        plots.feature_importance(ds["importance"], shap_mean, dirs["figures"] / "feature_importance.png")
        plots.shap_figures(explanation, cfg["downstream"]["shap_dependence_feature"], dirs["figures"])
        plots.pairplot(master_imputed, dirs["figures"] / "pairplot_modelling_dataset.png")
        best = ds["metrics"].sort_values("rmse").iloc[0]
        downstream_summary = {"best_model": best["model"], "rmse": best["rmse"], "r2": best["r2"]}
        timings["downstream"] = time.time() - t0

    grid_path = Path("results/hyperparameter_grid.csv")
    if grid_path.exists():
        plots.hyperparameter_parallel_coordinates(pd.read_csv(grid_path),
                                                  dirs["figures"] / "hyperparameter_parallel_coordinates.png")

    cmab_row = summary[summary["method"] == "CMAB (ours)"].iloc[0]
    result = {
        "cmab_benchmark": {k: float(cmab_row[k]) for k in
                           ("rmse_pooled", "r2_pooled", "rmse_mean_of_columns", "r2_mean_of_columns")},
        "cmab_strategy_mix_benchmark_pct": dict(zip(strategy_mix["arm"], strategy_mix["percent"].round(1))),
        "n_imputed_master": int(raw.isna().sum().sum()),
        "reference_check": reference_check,
        "downstream_best": downstream_summary,
        "runtime_seconds": {k: round(v, 1) for k, v in timings.items()},
        "environment": env,
    }
    with open(out / "summary.json", "w") as f:
        json.dump(result, f, indent=2, default=float)
    log.info("Done. Results in %s", out)
    return result
