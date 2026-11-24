# Context-Aware Missing Data Imputation Using Reinforcement Learning

Code and data for the paper *Context-Aware Missing Data Imputation Using Reinforcement Learning* (Pandey, Sharma and Ray).

> **Branch:** the code and results for the paper are on **`master`**, the primary branch of this repository. Please use `master`, not `main`.

Datasets compiled from the literature on microbially induced calcite precipitation (MICP) are incomplete, because different studies report different parameters. The dataset used here has 1,155 specimens compiled from 105 published laboratory studies ([`data/SOURCES.md`](data/SOURCES.md)). This repository imputes each missing value by letting a reinforcement-learning agent choose, cell by cell, which of three imputers to use: K-nearest neighbours, iterative Random Forest or iterative XGBoost. It then uses the completed dataset to predict unconfined compressive strength (UCS) and explains the predictions with SHAP.

One command reproduces every number, table and figure:

```bash
python scripts/run_pipeline.py
```

## Method in brief

Imputation is framed as a **contextual multi-armed bandit** whose Q-values come from a small neural network (a deep Q-network, DQN).

| Component | Definition |
|---|---|
| **State** (context, 10-dim) | The record's 7 feature values (any other gap filled with the mean of its own column), plus the mean, standard deviation and missing ratio of the column being imputed. Computed from the *current* dataset, so it changes as gaps are filled. |
| **Actions** (3 arms) | KNN imputer (k = 15), `IterativeImputer` + Random Forest, `IterativeImputer` + XGBoost. The chosen arm fills only the current cell. |
| **Reward** | $R_a = -\lvert x_\text{true} - \hat x_a\rvert$, computed for **all** arms at every step. |
| **Q-network** | 10 → 32 → 16 → 3 MLP, ReLU, dropout 0.3 after the first hidden layer, He initialisation, Adam (lr 5e-4, weight decay 1e-4), StepLR (8, 0.8). |
| **Loss** | $\alpha\,\mathcal L_\text{rank} + \beta\,\mathcal L_\text{regret}$ with margin $m = 0.5$ and $\alpha = \beta = 0.5$. The ranking term averages the hinge $\max(0, m + Q_j - Q_i)$ over every arm pair with $R_i > R_j$; the regret term penalises $Q_{a_\text{chosen}} > Q_{a_\text{best}}$. |
| **Policy** | ε-greedy while training (ε₀ = 0.95, decay 0.98 per episode), greedy at inference. |
| **Training** | Self-supervised: an observed cell is hidden, all arms are scored against its true value, and the chosen arm's estimate is written back (dynamic update). 30 episodes with progressive sampling of 100 / 50 / 20 cells per episode (first 20% / next 40% / last 40% of episodes). |

The full description is in [`docs/methodology_and_results.pdf`](docs/methodology_and_results.pdf). The code is in [`src/cmab_impute/`](src/cmab_impute/). Details where the code and the written method differ are listed in [`docs/implementation_notes.md`](docs/implementation_notes.md).

## Repository layout

```
├── configs/
│   ├── final.yaml            # every hyperparameter of the reported run
│   ├── smoke.yaml            # tiny config for the smoke test
│   └── ablations/            # variants compared in the Ablations section
├── data/
│   ├── raw/                  # input dataset (1,155 rows x 7 variables)
│   ├── processed/            # exact benchmark mask of the reported run
│   ├── reference/            # imputed dataset produced by the original notebook
│   ├── dormant/              # earlier intermediate files, not used
│   ├── README.md             # columns, units, how the missingness is generated
│   └── SOURCES.md            # the 105 studies the dataset was compiled from
├── src/cmab_impute/
│   ├── data.py               # loading, benchmark construction, scaling
│   ├── imputers.py           # the three arms and the baselines
│   ├── environment.py        # context, reward, arm evaluation, progressive sampling
│   ├── model.py              # Q-network
│   ├── loss.py               # CombinedBanditLoss (ranking + regret)
│   ├── agent.py              # training loop and greedy imputation
│   ├── metrics.py            # RMSE / R² on masked cells
│   ├── downstream.py         # nine UCS regressors, Optuna, permutation importance
│   ├── plots.py              # all figures except the next one
│   ├── hyperparameter_figure.py  # hyperparameter-search figure (from the notebook)
│   └── pipeline.py           # end-to-end orchestration
├── scripts/
│   ├── run_pipeline.py       # single entry point
│   ├── plot_hyperparameter_grid.py  # hyperparameter-search figure on its own
│   └── run_gain_baseline.py  # optional GAIN baseline (needs TensorFlow)
├── results/
│   ├── final/                # outputs of the reported run (see below)
│   ├── ablation_summary.csv  # benchmark scores of the ablation variants
│   └── hyperparameter_grid.csv
├── tests/test_smoke.py
├── docs/methodology_and_results.pdf
├── archive/notebooks/        # original Colab notebooks, with outputs
├── Dockerfile                # Linux x86-64 environment used for results/final
├── requirements.txt          # pinned versions
└── CITATION.cff
```

## Installation

Python 3.10 or newer (the reference run used 3.12).

```bash
git clone -b master https://github.com/MukundSharma11/Context-Aware-Missing-Data-Imputation-Using-Reinforcement-Learning.git
cd Context-Aware-Missing-Data-Imputation-Using-Reinforcement-Learning
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

On macOS, XGBoost needs the OpenMP runtime (`brew install libomp`). On Google Colab, also run `pip install -r requirements.txt` first. Colab's preinstalled library versions differ from the pinned ones and change the results (see Reproducibility).

## Usage

```bash
pytest -q                                                 # unit tests + 1-minute end-to-end smoke run
python scripts/run_pipeline.py                            # full run, configs/final.yaml -> results/final/
python scripts/run_pipeline.py --config configs/smoke.yaml
python scripts/run_pipeline.py --tune                     # also re-run the Optuna search (50 trials)
python scripts/run_pipeline.py --output-dir results/my_run
python scripts/run_pipeline.py --reuse-imputation           # redo everything after the bandit stages of results/final
python scripts/run_pipeline.py --config configs/ablations/dropout_all_layers.yaml --benchmark-only
```

The pipeline runs these stages in order:

1. **Data:** load the raw file and build the masked benchmark (339 records, 223 masked cells).
2. **Baselines:** mean, median and mode imputation, KNN, iterative RF and iterative XGBoost on the benchmark.
3. **CMAB on the benchmark:** train, impute the masked cells, score against the ground truth.
4. **CMAB on the master dataset:** retrain on all observed cells and fill the real gaps, giving the modelling dataset (1,155 records, 551 imputed values).
5. **Downstream:** nine regressors predict UCS from the imputed dataset, plus permutation importance and SHAP.
6. **Figures:** every figure in the paper.

### Outputs

Everything is written to `results/<run>/`. The reported run is committed in [`results/final/`](results/final/).

| File | Content | Paper |
|---|---|---|
| `summary.json` | headline numbers, runtime per stage, package versions, check against the original output | – |
| `imputation/benchmark_summary.csv` | RMSE and R² of every method on the masked cells (pooled and mean of columns) | imputation accuracy, Fig. 11 |
| `imputation/benchmark_per_column.csv` | the same per column and method | – |
| `imputation/cmab_strategy_mix_benchmark.csv` | how often each arm was chosen | strategy mix |
| `imputation/cmab_training_history_*.csv` | loss, ε, learning rate and arm counts per episode | – |
| `imputation/cmab_imputation_log_*.csv` | the arm and value chosen for every imputed cell | – |
| `imputation/missing_vs_imputed_summary.csv` | observed vs imputed statistics per column | Table 2 |
| `imputation/distribution_tests.csv` | Levene and Welch tests, master vs sub-sample | Fig. 8 |
| `data/micp_imputed_cmab.csv` | the completed dataset used for modelling (1,155 records) | – |
| `data/benchmark_*.csv` | benchmark ground truth, masked input and CMAB output | – |
| `downstream/model_metrics.csv` | RMSE, MSE, MAE and R² of the nine regressors on the test set | Table 3 |
| `downstream/shap_mean_abs.csv`, `permutation_importance.csv` | feature importance | Table 4 |
| `checkpoints/cmab_benchmark.pt`, `cmab_master.pt` | trained Q-network weights | – |
| `checkpoints/xgb_tuned_ucs.json` | tuned XGBoost UCS model | – |
| `figures/*.png` | all figures (see Figures below) | Figs. 4–15 |
| `run.log`, `config_used.yaml` | full log and the exact configuration | – |

## Results

### Imputation on the masked benchmark

These are the 223 artificially masked cells of the 339-record benchmark, in standardised units, from the run in `results/final/` (Linux x86-64).

| Method | RMSE (pooled) ↓ | R² (pooled) ↑ | RMSE (mean of columns) ↓ |
|---|---|---|---|
| Mean | 0.934 | −0.019 | 0.917 |
| Median | 1.016 | −0.206 | 0.946 |
| Mode | 1.349 | −1.127 | 1.254 |
| KNN (k = 15) | 0.674 | 0.469 | 0.689 |
| Iterative XGBoost | 0.669 | 0.477 | 0.736 |
| Iterative Random Forest | 0.644 | 0.515 | 0.648 |
| **CMAB (ours)** | **0.608** | **0.568** | **0.549** |

The bandit chose KNN for 99 (44%), Random Forest for 88 (39%) and XGBoost for 36 (16%) of the 223 masked cells. Per-column scores are in `imputation/benchmark_per_column.csv`.

*Pooled* RMSE treats all 223 cells equally and is the fairer comparison. *Mean of columns* averages the seven per-column RMSEs, so the UCS column, with only 2 masked cells, counts as much as OD600, with 65.

### Ablations

Three implementation details were tested on the same benchmark, changing one at a time from the final configuration. Each variant has a config in [`configs/ablations/`](configs/ablations/) and runs in about an hour with `--benchmark-only`. The table is [`results/ablation_summary.csv`](results/ablation_summary.csv).

| Variant | Context gaps filled with | Ranking loss over | Dropout after | RMSE (pooled) ↓ | RMSE (mean of columns) ↓ |
|---|---|---|---|---|---|
| **Final** (`configs/final.yaml`) | own column's mean | all pairs with $R_i > R_j$ (Eq. 3) | first hidden layer | **0.608** | **0.549** |
| `ranking_violated_pairs` | own column's mean | wrongly ordered pairs only | first hidden layer | 0.616 | 0.571 |
| `original_notebook` | mean of the column being imputed | wrongly ordered pairs only | first hidden layer | 0.624 | 0.584 |
| `dropout_all_layers` | own column's mean | all pairs with $R_i > R_j$ | both hidden layers | 0.647 | 0.645 |
| Iterative Random Forest (best baseline) | – | – | – | 0.644 | 0.648 |

Filling context gaps with each column's own mean and averaging the ranking loss over all pairs, as described in the paper, both help a little. Dropout after both hidden layers makes the bandit worse than the Random Forest baseline, probably because the other hyperparameters were tuned with dropout after the first layer only. The differences between the first three rows are about as large as the variation between machines (see Reproducibility), so they show that the paper's formulation is at least as good as the notebook's, not that it's clearly better.

### Prediction of UCS on the imputed dataset

This uses the 1,155-record dataset completed by the bandit (551 cells imputed). The data are standardised and split 80/20 with `random_state=42`; scores are on the test set, in standardised units. Repeated k-fold cross-validation can be added with `downstream.cv` (see `configs/final.yaml`).

| Model | RMSE ↓ | MSE ↓ | MAE ↓ | R² ↑ |
|---|---|---|---|---|
| Linear regression | 0.816 | 0.665 | 0.361 | 0.274 |
| Lasso (α = 0.01) | 0.818 | 0.669 | 0.359 | 0.270 |
| Ridge | 0.816 | 0.665 | 0.361 | 0.274 |
| Decision tree | 0.621 | 0.386 | 0.214 | 0.579 |
| Random forest | 0.549 | 0.301 | 0.196 | 0.671 |
| AdaBoost | 0.760 | 0.578 | 0.557 | 0.369 |
| XGBoost (default) | 0.506 | 0.256 | 0.188 | 0.721 |
| Neural network (128-64-16) | 0.584 | 0.342 | 0.255 | 0.627 |
| **XGBoost + Optuna parameters** | **0.471** | **0.222** | 0.193 | **0.758** |

XGBoost with the Optuna parameters predicts UCS best, about 7% lower RMSE than default XGBoost, followed by Random Forest and the neural network. The linear models reach only R² ≈ 0.27, so the UCS response is strongly nonlinear.

The "Optuna" row uses the parameters found by the original search. Run `--tune` to search again on this dataset.

By mean |SHAP| of the tuned XGBoost model, the most important features are calcite content (FCaCO₃, 46%), OD600 (16%), Cu (14%), D50 (12%), Mu (9%) and Mca (4%). The permutation importance of the Random Forest (`downstream/permutation_importance.csv`) gives the same top feature, followed by Cu.

## Figures

All figures are written to [`results/final/figures/`](results/final/figures/). A few of them:

| Imputation accuracy on the masked benchmark | Hyperparameter search (Table 1) |
|---|---|
| ![Imputation RMSE and R²](results/final/figures/imputation_rmse_r2_comparison.png) | ![Parallel coordinates](results/final/figures/hyperparameter_parallel_coordinates.png) |
| **Observed vs imputed values** | **Feature importance** |
| ![Observed vs imputed](results/final/figures/observed_vs_imputed_distributions.png) | ![Feature importance](results/final/figures/feature_importance.png) |

| Paper | File in `results/final/figures/` |
|---|---|
| Fig. 4 | `hyperparameter_parallel_coordinates.png` |
| Fig. 5 | `missing_matrix_master.png` |
| Fig. 6 | `pairplot_modelling_dataset.png` |
| Fig. 7 | `missing_counts.png` |
| Fig. 8 | `distribution_master_vs_subsample.png` |
| Fig. 9 | `correlation_matrices.png` |
| Fig. 10 | `observed_vs_imputed_distributions.png` |
| Fig. 11 | `imputation_rmse_r2_comparison.png` |
| Fig. 12 | `feature_importance.png` |
| Fig. 13 | `shap_beeswarm.png` |
| Fig. 14 | `shap_dependence_FCaCO3.png` |
| Fig. 15 | `shap_waterfall_record0.png`, `shap_force_record0.png` |
| – | `cmab_training_*.png` (training curves), `cmab_actual_vs_imputed.png`, `downstream_metrics_*.png`, `shap_bar.png` |

Figs. 1–3 of the paper are diagrams and are not produced by the code.

## Reproducibility

- **Seeds.** Python, NumPy and PyTorch are seeded with 42 (`cmab_impute.seed.set_seed`). Every scikit-learn and XGBoost estimator, data shuffle and the bandit's ε-greedy draws use explicit seeds. PyTorch runs with `use_deterministic_algorithms(True)`.
- **Benchmark mask.** The exact mask is shipped in `data/processed/benchmark_mask.csv`. See [`data/README.md`](data/README.md) for why it can't be regenerated bit-for-bit from the seed on every CPU.
- **Determinism on one machine.** Run twice on the same machine, the pipeline gives identical results. The Random Forest arm is kept single-threaded on purpose: with several threads, the trees' predictions are summed in a different order on each run.

### Expect slightly different numbers on a different machine

The CMAB results are **not bit-for-bit reproducible across machines**, and its exact score varies within a narrow band. These are three runs of identical code, data, seeds and hyperparameters, using the original notebook's implementation (`configs/ablations/original_notebook.yaml`):

| Run | Machine | CMAB RMSE (mean of columns) | Best baseline (RF, mean of columns) |
|---|---|---|---|
| Original notebook (`archive/notebooks/imputation_notebook.ipynb`) | Google Colab | 0.574 | 0.648 |
| Earlier notebook, same configuration | Google Colab, another session | 0.555 | 0.648 |
| This repository, Docker image | Linux x86-64 | 0.584 | 0.648 |

In all three runs the bandit beats every baseline. The variation has these causes:

1. **Floating-point differences between CPUs.** KNN breaks ties between equally distant neighbours, and the dataset has many duplicate rows. Random Forest split search and XGBoost histogram sums also round slightly differently on different CPU types (Intel vs AMD vs ARM, and AVX-512 vs AVX2 code paths). Free Colab sessions land on different CPU types, which is why two Colab sessions disagree.
2. **Amplification through sequential updates.** Every imputed value is written back into the dataset and becomes input to later contexts, fits and rewards. A difference in the 16th decimal can tip a KNN tie, change a reward, change one greedy arm choice, and from then on the runs drift apart. In the three runs above, the arms chosen are identical for the first five training episodes; only after that do the runs start to differ.
3. **ε-greedy exploration and dropout.** Both are seeded, but they consume randomness at points that depend on the data, so a changed decision shifts everything after it.

4. **Library versions.** A single XGBoost fit already gives different results across releases. With the pinned versions in `requirements.txt` (xgboost 3.0.5), the XGBoost baseline reproduces the original notebook's 0.668699 exactly. On a 2026 Colab runtime with its preinstalled xgboost, the same baseline gives 0.738959. Install `requirements.txt` first, including on Colab, before installing the package.

The baselines are single, non-sequential fits, so they are far less sensitive. Mean, median and mode imputation give identical results everywhere. KNN, Random Forest and XGBoost match the original notebook to six decimals on Linux x86-64 and differ only in the third or fourth decimal on Apple Silicon.

To rerun in the same environment as `results/final/`:

```bash
docker build --platform linux/amd64 -t cmab-impute .
docker run --rm --platform linux/amd64 -v "$PWD/results:/app/results" cmab-impute
```
- **Runtime and hardware.** The run in `results/final/` took about 1 h 30 min in Docker (`linux/amd64`, emulated) on an Apple M1 MacBook Air (8 cores): 41 min for the benchmark bandit, 48 min for the master bandit, and under a minute for everything else. `--reuse-imputation` redoes only the steps after the two bandit stages. Nearly all the time goes into refitting the three imputers at each of the ~3,700 bandit steps. Natively on Apple Silicon or a recent x86 CPU it runs about 2.5× faster. `configs/smoke.yaml` runs end to end in about a minute. No GPU is needed.

## Hyperparameter search

[`results/hyperparameter_grid.csv`](results/hyperparameter_grid.csv) lists the six configurations that were tried, with their mean-of-columns RMSE. The "Optimal" row is the final configuration and reports the final run in `results/final/`; the other five are single, unseeded runs of the original notebook's implementation. The pipeline draws them as a parallel-coordinates plot (`figures/hyperparameter_parallel_coordinates.png`) with the plotting code of the last cell of `archive/notebooks/cmab_hyperparameter_grid.ipynb`, now in [`cmab_impute/hyperparameter_figure.py`](src/cmab_impute/hyperparameter_figure.py). To draw it on its own, run `python scripts/plot_hyperparameter_grid.py`. The final configuration, `configs/final.yaml`, keeps the optimal run's hyperparameters and changes only the context fill and the ranking loss (see Ablations).

## Optional: GAIN baseline

```bash
pip install -r requirements-gain.txt
git clone https://github.com/jsyoon0823/GAIN.git external/GAIN
python scripts/run_gain_baseline.py
```

This writes `results/final/imputation/gain_baseline.csv` (mean and standard deviation over 5 repeats). GAIN is kept out of the main pipeline because it needs TensorFlow and third-party code.

## Citation

```bibtex
@article{pandey2026cmab,
  title   = {Context-Aware Missing Data Imputation Using Reinforcement Learning},
  author  = {Pandey, Shivam and Sharma, Mukund and Ray, Ravi},
  year    = {2026},
  note    = {Code: https://github.com/MukundSharma11/Context-Aware-Missing-Data-Imputation-Using-Reinforcement-Learning}
}
```

## References

The full reference list is in the paper. The 105 studies the dataset was compiled from are listed in [`data/SOURCES.md`](data/SOURCES.md). The optional GAIN baseline uses the authors' reference implementation: J. Yoon, J. Jordon and M. van der Schaar, "GAIN: Missing Data Imputation using Generative Adversarial Nets", *ICML* 2018.

## License

Code: [MIT](LICENSE). Data: CC BY 4.0 (see [`data/README.md`](data/README.md)).
