# Archive

The original Google Colab notebooks, kept unchanged and with their outputs. The code in `src/cmab_impute/` is a refactor of these notebooks, and `scripts/run_pipeline.py` replaces running them by hand. The final method differs from the notebooks in two details, the context fill and the ranking loss, which now follow the paper. `configs/ablations/original_notebook.yaml` reproduces the notebooks' implementation (see `docs/implementation_notes.md`).

| Notebook | Now in |
|---|---|
| `notebooks/imputation_notebook.ipynb` | `data.py`, `imputers.py`, `environment.py`, `model.py`, `loss.py`, `agent.py`, `metrics.py`, `pipeline.py` |
| `notebooks/models_notebook.ipynb` | `downstream.py` and the downstream stage of `pipeline.py` |
| `notebooks/cmab_hyperparameter_grid.ipynb` | last code cell → `hyperparameter_figure.py` and `scripts/plot_hyperparameter_grid.py`; its values → `results/hyperparameter_grid.csv` |

The notebooks read files from Google Drive (`/content/drive/MyDrive/...`). `ML Data.xlsx` is now `data/raw/micp_raw.xlsx`, and `Final Imputed Dataset 3.xlsx` is now `data/reference/micp_imputed_cmab_notebook.xlsx`.

Earlier exploratory notebooks, an unrelated concrete-strength project and copies of reference papers were removed from the tree. They remain in the git history before the refactor commit.
