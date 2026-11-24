"""Reproduce every result in the paper with one command.

    python scripts/run_pipeline.py                       # full run, configs/final.yaml
    python scripts/run_pipeline.py --config configs/smoke.yaml   # ~1 minute check
    python scripts/run_pipeline.py --config configs/ablations/dropout_all_layers.yaml --benchmark-only

Outputs (metrics CSVs, imputed dataset, checkpoints, figures, run log and
summary.json) are written to the ``output_dir`` set in the config.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from cmab_impute.config import load_config
from cmab_impute.pipeline import run

REPO_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/final.yaml", help="YAML config file")
    parser.add_argument("--output-dir", help="override output_dir from the config")
    parser.add_argument("--tune", action="store_true", help="re-run the Optuna search for the tuned XGBoost")
    parser.add_argument("--skip-downstream", action="store_true", help="stop after imputation")
    parser.add_argument("--benchmark-only", action="store_true",
                        help="stop after the scored benchmark (baselines + CMAB), e.g. for ablations")
    parser.add_argument("--reuse-imputation", action="store_true",
                        help="reuse both bandit stages of the earlier run in output_dir and redo everything after them")
    args = parser.parse_args()

    os.chdir(REPO_ROOT)  # all paths in the configs are relative to the repository root
    cfg = load_config(args.config)
    if args.output_dir:
        cfg["output_dir"] = args.output_dir
    if args.tune:
        cfg["downstream"]["optuna"]["enabled"] = True

    result = run(cfg, skip_downstream=args.skip_downstream, benchmark_only=args.benchmark_only,
                 reuse_imputation=args.reuse_imputation)
    print(json.dumps({k: v for k, v in result.items() if k != "environment"}, indent=2, default=float))


if __name__ == "__main__":
    main()
