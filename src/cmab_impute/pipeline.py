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
from .hyperparameter_figure import plot_hyperparameter_grid
from .imputers import ARM_NAMES, impute_frame
from .metrics import masked_metrics
from .seed import set_seed

log = logging.getLogger("cmab_impute")
PACKAGES = ["numpy", "pandas", "scipy", "scikit-learn", "xgboost", "torch", "matplotlib",
            "seaborn", "missingno", "shap", "optuna", "openpyxl", "PyYAML"]


def _setup_logging(out: Path, append: bool = False) -> None:
    out.mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s", "%H:%M:%S")
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    for handler in (logging.StreamHandler(), logging.FileHandler(out / "run.log", mode="a" if append else "w")):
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


def _rebuild_imputation(master_scaled: pd.DataFrame, imputation_log: pd.DataFrame) -> pd.DataFrame:
    """Imputed (scaled) master dataset from a saved imputation log; exact, the log stores every value."""
    imputed = master_scaled.copy()
    columns = list(imputed.columns)
    for row, column, value in imputation_log[["row", "column", "value_scaled"]].itertuples(index=False):
        imputed.iat[row, columns.index(column)] = value
    return imputed


def run(cfg: dict, skip_downstream: bool = False, benchmark_only: bool = False,
        reuse_imputation: bool = False) -> dict:
    """Run the pipeline. ``reuse_imputation`` skips both bandit stages and rebuilds their output
    from the files of an earlier run in the same ``output_dir``; everything after them is redone."""
    out = Path(cfg["output_dir"])
    dirs = {k: out / k for k in ("imputation", "downstream", "data", "checkpoints", "figures")}
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    previous_timings = {}
    if reuse_imputation:
        with open(out / "summary.json") as f:
            previous_timings = json.load(f)["runtime_seconds"]
    _setup_logging(out, append=reuse_imputation)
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
    # The bandit fills every gap of the master dataset; records with no value at all are
    # then left out of the modelling dataset and its statistics (data.drop_empty_records).
    empty = bench.master.isna().all(axis=1)
    keep = ~empty if cfg["data"].get("drop_empty_records") else pd.Series(True, index=bench.master.index)
    raw = bench.master.loc[keep]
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

    if reuse_imputation:
        log.info("Reusing the bandit stages of the run in %s", out)
        summary = pd.read_csv(dirs["imputation"] / "benchmark_summary.csv")
        strategy_mix = pd.read_csv(dirs["imputation"] / "cmab_strategy_mix_benchmark.csv")
        timings.update({k: previous_timings[k] for k in ("baselines", "cmab_benchmark", "cmab_master")
                        if k in previous_timings})
    else:
        summary, strategy_mix = _benchmark_stages(cfg, bench, mask, dirs, timings, seed)
    cmab_row = summary[summary["method"] == "CMAB (ours)"].iloc[0]
    result = {
        "cmab_benchmark": {k: float(cmab_row[k]) for k in
                           ("rmse_pooled", "r2_pooled", "rmse_mean_of_columns", "r2_mean_of_columns")},
        "cmab_strategy_mix_benchmark_pct": dict(zip(strategy_mix["arm"], strategy_mix["percent"].round(1))),
    }
    if benchmark_only:
        return _write_result(out, result, timings, env)

    # ----------------------------------------- CMAB on the master dataset
    if reuse_imputation:
        master_log = pd.read_csv(dirs["imputation"] / "cmab_imputation_log_master.csv", float_precision="round_trip")
        master_imputed_scaled = _rebuild_imputation(bench.master_scaled, master_log)
        master_history = pd.read_csv(dirs["imputation"] / "cmab_training_history_master.csv")
    else:
        # No re-seeding here: the master model continues the global torch RNG stream.
        t0 = time.time()
        log.info("Training CMAB on the master dataset and imputing its %d gaps", int(bench.master.isna().sum().sum()))
        cmab_master = CMABImputer(cfg["cmab"], cfg["arms"], seed).fit(bench.master_scaled)
        master_imputed_scaled, master_log = cmab_master.transform(bench.master_scaled)
        master_history = cmab_master.history.to_frame()
        master_history.to_csv(dirs["imputation"] / "cmab_training_history_master.csv", index=False)
        master_log.to_csv(dirs["imputation"] / "cmab_imputation_log_master.csv", index=False)
        cmab_master.save(dirs["checkpoints"] / "cmab_master.pt")
        timings["cmab_master"] = time.time() - t0
    master_imputed = pd.DataFrame(bench.master_scaler.inverse_transform(master_imputed_scaled),
                                  columns=raw.columns).loc[keep]
    log.info("Modelling dataset: %d records, %d imputed values", len(master_imputed), int(raw.isna().sum().sum()))
    master_imputed.to_csv(dirs["data"] / "micp_imputed_cmab.csv", index=False)
    table1 = _missing_vs_imputed(raw, master_imputed)
    table1.to_csv(dirs["imputation"] / "missing_vs_imputed_summary.csv", index=False)
    plots.observed_vs_imputed(raw, master_imputed, dirs["figures"] / "observed_vs_imputed_distributions.png")
    plots.training_history(master_history, "Master", dirs["figures"] / "cmab_training_master.png")
    plots.correlation_heatmaps({"(a) Master": raw, "(b) Sub-sample": bench.incomplete, "(c) Modelling dataset": master_imputed},
                               dirs["figures"] / "correlation_matrices.png")
    master_imputed = master_imputed.reset_index(drop=True)
    raw = raw.reset_index(drop=True)

    reference_check = None
    ref_path = Path(cfg["data"]["raw_path"]).parent.parent / "reference" / "micp_imputed_cmab_notebook.xlsx"
    if ref_path.exists() and not cfg["data"].get("max_rows_per_split"):
        ref = pd.read_excel(ref_path).loc[keep.to_numpy()].reset_index(drop=True)
        diff = (master_imputed - ref[master_imputed.columns]).abs() / raw.std()
        reference_check = {"reference_file": str(ref_path),
                           "max_abs_diff_in_column_std": float(diff.max().max()),
                           "n_cells_differing_gt_1e-6_std": int((diff > 1e-6).sum().sum())}
        log.info("Imputed dataset vs original notebook output: %s", reference_check)
    return _downstream_and_finish(cfg, out, dirs, raw, master_imputed, result, reference_check,
                                  skip_downstream, timings, env, seed)


def _benchmark_stages(cfg, bench, mask, dirs, timings, seed):
    """Baselines and the bandit on the masked benchmark; writes their outputs."""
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
    return summary, strategy_mix


def _downstream_and_finish(cfg, out, dirs, raw, master_imputed, result, reference_check,
                           skip_downstream, timings, env, seed):
    # ------------------------------------------------------------ downstream
    downstream_summary = None
    if not skip_downstream:
        t0 = time.time()
        set_seed(seed)
        ds = run_downstream(master_imputed, cfg["downstream"], seed)
        ds["metrics"].to_csv(dirs["downstream"] / "model_metrics.csv", index=False)
        cv = ds["cv_summary"] is not None
        if cv:
            ds["cv_summary"].to_csv(dirs["downstream"] / "model_metrics_cv.csv", index=False)
            ds["cv_folds"].to_csv(dirs["downstream"] / "model_metrics_cv_folds.csv", index=False)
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
        plots.downstream_metrics(ds["cv_summary"] if cv else ds["metrics"], dirs["figures"] / "downstream_metrics_bars.png",
                                 dirs["figures"] / "downstream_metrics_heatmap.png")
        plots.feature_importance(ds["importance"], shap_mean, dirs["figures"] / "feature_importance.png")
        plots.shap_figures(explanation, cfg["downstream"]["shap_dependence_feature"], dirs["figures"])
        plots.pairplot(master_imputed, dirs["figures"] / "pairplot_modelling_dataset.png")
        if cv:
            best = ds["cv_summary"].sort_values("rmse_mean").iloc[0]
            downstream_summary = {"best_model": best["model"], "cv": f"{ds['cv_folds']['fold'].nunique()} folds",
                                  "rmse_mean": best["rmse_mean"], "rmse_std": best["rmse_std"],
                                  "r2_mean": best["r2_mean"], "r2_std": best["r2_std"]}
        else:
            best = ds["metrics"].sort_values("rmse").iloc[0]
            downstream_summary = {"best_model": best["model"], "rmse": best["rmse"], "r2": best["r2"]}
        timings["downstream"] = time.time() - t0

    plot_hyperparameter_grid(dirs["figures"] / "hyperparameter_parallel_coordinates.png")

    result.update({
        "n_records_master": len(raw),
        "n_imputed_master": int(raw.isna().sum().sum()),
        "reference_check": reference_check,
        "downstream_best": downstream_summary,
    })
    return _write_result(out, result, timings, env)


def _write_result(out: Path, result: dict, timings: dict, env: dict) -> dict:
    result = {**result, "runtime_seconds": {k: round(v, 1) for k, v in timings.items()}, "environment": env}
    with open(out / "summary.json", "w") as f:
        json.dump(result, f, indent=2, default=float)
    log.info("Done. Results in %s", out)
    return result
