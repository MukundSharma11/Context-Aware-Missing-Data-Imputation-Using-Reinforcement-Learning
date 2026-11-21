"""Optional GAIN baseline (Yoon et al., 2018) on the same masked benchmark.

GAIN needs TensorFlow and the authors' reference code, so it is kept out of the
main pipeline. Setup:

    pip install -r requirements-gain.txt
    git clone https://github.com/jsyoon0823/GAIN.git external/GAIN
    python scripts/run_gain_baseline.py

Writes ``<output_dir>/imputation/gain_baseline.csv`` with the mean and standard
deviation over ``--repeats`` runs, scored exactly like the other baselines
(standardised units, pooled over all masked cells).
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
from sklearn.preprocessing import MinMaxScaler

from cmab_impute.config import load_config
from cmab_impute.data import build_benchmark, load_raw
from cmab_impute.metrics import masked_metrics
from cmab_impute.seed import set_seed

REPO_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/final.yaml")
    parser.add_argument("--gain-dir", default="external/GAIN", help="clone of github.com/jsyoon0823/GAIN")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--hint-rate", type=float, default=0.3)
    parser.add_argument("--alpha", type=float, default=100)
    parser.add_argument("--iterations", type=int, default=500)
    args = parser.parse_args()

    os.chdir(REPO_ROOT)
    gain_dir = Path(args.gain_dir)
    if not (gain_dir / "gain.py").exists():
        sys.exit(f"GAIN code not found in {gain_dir}. Run: git clone https://github.com/jsyoon0823/GAIN.git {gain_dir}")
    sys.path.insert(0, str(gain_dir))
    from gain import gain  # noqa: E402

    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    import tensorflow as tf
    tf.random.set_seed(cfg["seed"])

    bench = build_benchmark(load_raw(cfg), cfg)
    mask = bench.incomplete.isna()
    gain_params = {"batch_size": args.batch_size, "hint_rate": args.hint_rate,
                   "alpha": args.alpha, "iterations": args.iterations}

    rows = []
    for rep in range(args.repeats):
        scaler = MinMaxScaler()
        data = scaler.fit_transform(bench.incomplete)
        imputed = pd.DataFrame(scaler.inverse_transform(gain(data, gain_params)), columns=bench.incomplete.columns)
        # Score in the same standardised space as every other method.
        imputed_scaled = pd.DataFrame(
            (imputed.values - bench.complete.mean().values) / bench.complete.std(ddof=0).values,
            columns=imputed.columns)
        _, summary = masked_metrics(bench.complete_scaled, imputed_scaled, mask)
        rows.append({"repeat": rep, **summary})
        print(f"repeat {rep}: pooled RMSE {summary['rmse_pooled']:.4f}")

    runs = pd.DataFrame(rows)
    commit = subprocess.run(["git", "-C", str(gain_dir), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    out = Path(cfg["output_dir"]) / "imputation"
    out.mkdir(parents=True, exist_ok=True)
    runs.assign(gain_commit=commit, **gain_params).to_csv(out / "gain_baseline.csv", index=False)
    print(runs.drop(columns="repeat").agg(["mean", "std"]).T)


if __name__ == "__main__":
    main()
