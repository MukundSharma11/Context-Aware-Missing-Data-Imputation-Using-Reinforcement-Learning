# Archive

The original Google Colab notebooks, kept unchanged and with their outputs, as a record of the run reported in the paper. The code in `src/cmab_impute/` is a refactor of these notebooks, and `scripts/run_pipeline.py` replaces running them by hand.

| Notebook | Now in |
|---|---|
| `notebooks/imputation_notebook.ipynb` | `data.py`, `imputers.py`, `environment.py`, `model.py`, `loss.py`, `agent.py`, `metrics.py`, `pipeline.py` |
| `notebooks/models_notebook.ipynb` | `downstream.py` and the downstream stage of `pipeline.py` |
| `notebooks/cmab_hyperparameter_grid.ipynb` | `results/hyperparameter_grid.csv` and `plots.hyperparameter_parallel_coordinates` |

The notebooks read files from Google Drive (`/content/drive/MyDrive/...`). `ML Data.xlsx` is now `data/raw/micp_raw.xlsx`, and `Final Imputed Dataset 3.xlsx` is now `data/reference/micp_imputed_cmab_notebook.xlsx`.

Earlier exploratory notebooks, an unrelated concrete-strength project and copies of reference papers were removed from the tree. They remain in the git history before the refactor commit.
