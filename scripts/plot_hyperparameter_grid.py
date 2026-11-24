"""Draw the parallel-coordinates figure of the hyperparameter search (Fig. 4 of the paper).

    python scripts/plot_hyperparameter_grid.py                 # -> results/hyperparameter_parallel_coordinates.png
    python scripts/plot_hyperparameter_grid.py --out fig4.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

from cmab_impute.hyperparameter_figure import plot_hyperparameter_grid

REPO_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=str(REPO_ROOT / "results" / "hyperparameter_parallel_coordinates.png"))
    args = parser.parse_args()
    plot_hyperparameter_grid(args.out)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
