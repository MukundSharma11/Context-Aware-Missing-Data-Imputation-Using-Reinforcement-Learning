# Context-Aware Missing Data Imputation Using Reinforcement Learning

Code and data for the paper *Context-Aware Missing Data Imputation Using Reinforcement Learning* (Pandey, Sharma and Ray).

Datasets compiled from the literature on microbially induced calcite precipitation (MICP) are incomplete, because different studies report different parameters. This repository imputes each missing value by letting a reinforcement-learning agent choose, cell by cell, which of three imputers to use: K-nearest neighbours, iterative Random Forest or iterative XGBoost. It then uses the completed dataset to predict unconfined compressive strength (UCS) and explains the predictions with SHAP.

One command reproduces every number, table and figure:

```bash
python scripts/run_pipeline.py
```

## Method in brief

Imputation is framed as a **contextual multi-armed bandit** whose Q-values come from a small neural network (a deep Q-network, DQN).

| Component | Definition |
|---|---|
| **State** (context, 10-dim) | The record's 7 feature values (gaps filled with a column mean), plus the mean, standard deviation and missing ratio of the column being imputed. Computed from the *current* dataset, so it changes as gaps are filled. |
| **Actions** (3 arms) | KNN imputer (k = 15), `IterativeImputer` + Random Forest, `IterativeImputer` + XGBoost. The chosen arm fills only the current cell. |
| **Reward** | $R_a = -\lvert x_\text{true} - \hat x_a\rvert$, computed for **all** arms at every step. |
| **Q-network** | 10 → 32 → 16 → 3 MLP, ReLU, dropout 0.3, He initialisation, Adam (lr 5e-4, weight decay 1e-4), StepLR (8, 0.8). |
| **Loss** | $\alpha\,\mathcal L_\text{rank} + \beta\,\mathcal L_\text{regret}$ with margin $m = 0.5$ and $\alpha = \beta = 0.5$. The ranking term pushes better arms to higher Q-values; the regret term penalises $Q_{a_\text{chosen}} > Q_{a_\text{best}}$. |
| **Policy** | ε-greedy while training (ε₀ = 0.95, decay 0.98 per episode), greedy at inference. |
| **Training** | Self-supervised: an observed cell is hidden, all arms are scored against its true value, and the chosen arm's estimate is written back (dynamic update). 30 episodes with progressive sampling of 100 / 50 / 20 cells per episode (first 20% / next 40% / last 40% of episodes). |

The full description is in [`docs/methodology_and_results.pdf`](docs/methodology_and_results.pdf). The code is in [`src/cmab_impute/`](src/cmab_impute/). Details where the code and the written method differ are listed in [`docs/implementation_notes.md`](docs/implementation_notes.md).

## Repository layout

```
├── configs/
│   ├── final.yaml            # every hyperparameter of the reported run
│   └── smoke.yaml            # tiny config for the smoke test
├── data/
│   ├── raw/                  # input dataset (1,155 records x 7 variables)
│   ├── processed/            # exact benchmark mask of the reported run
│   ├── reference/            # imputed dataset produced by the original notebook
│   ├── dormant/              # earlier intermediate files, not used
│   └── README.md             # columns, units, how the missingness is generated
├── src/cmab_impute/
│   ├── data.py               # loading, benchmark construction, scaling
│   ├── imputers.py           # the three arms and the baselines
│   ├── environment.py        # context, reward, arm evaluation, progressive sampling
│   ├── model.py              # Q-network
│   ├── loss.py               # CombinedBanditLoss (ranking + regret)
│   ├── agent.py              # training loop and greedy imputation
│   ├── metrics.py            # RMSE / R² on masked cells
│   ├── downstream.py         # nine UCS regressors, Optuna, permutation importance
│   ├── plots.py              # all figures
│   └── pipeline.py           # end-to-end orchestration
├── scripts/
│   ├── run_pipeline.py       # single entry point
│   └── run_gain_baseline.py  # optional GAIN baseline (needs TensorFlow)
├── results/
│   ├── final/                # outputs of the reported run (see below)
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
git clone https://github.com/MukundSharma11/Context-Aware-Missing-Data-Imputation-Using-Reinforcement-Learning.git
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
```

The pipeline runs these stages in order:

1. **Data:** load the raw file and build the masked benchmark (339 records, 223 masked cells).
2. **Baselines:** mean, median and mode imputation, KNN, iterative RF and iterative XGBoost on the benchmark.
3. **CMAB on the benchmark:** train, impute the masked cells, score against the ground truth.
4. **CMAB on the master dataset:** retrain on all observed cells and fill the 551 real gaps, giving the modelling dataset.
5. **Downstream:** nine regressors predict UCS from the imputed dataset, plus permutation importance and SHAP.
6. **Figures:** every figure in the paper.

### Outputs

Everything is written to `results/<run>/`. The reported run is committed in [`results/final/`](results/final/).

| File | Content | Paper |
|---|---|---|
| `summary.json` | headline numbers, runtime per stage, package versions, check against the original output | – |
| `imputation/benchmark_summary.csv` | RMSE and R² of every method on the masked cells (pooled and mean of columns) | imputation comparison |
| `imputation/benchmark_per_column.csv` | the same per column and method | – |
| `imputation/cmab_strategy_mix_benchmark.csv` | how often each arm was chosen | strategy mix |
| `imputation/cmab_training_history_*.csv` | loss, ε, learning rate and arm counts per episode | – |
| `imputation/cmab_imputation_log_*.csv` | the arm and value chosen for every imputed cell | – |
| `imputation/missing_vs_imputed_summary.csv` | observed vs imputed statistics per column | Table 1 |
| `imputation/distribution_tests.csv` | Levene and Welch tests, master vs sub-sample | Fig. 4 |
| `data/micp_imputed_cmab.csv` | the completed dataset used for modelling | – |
| `data/benchmark_*.csv` | benchmark ground truth, masked input and CMAB output | – |
| `downstream/model_metrics.csv` | RMSE, MSE, MAE and R² of the nine regressors | Table 2 |
| `downstream/shap_mean_abs.csv`, `permutation_importance.csv` | feature importance | Table 3 |
| `checkpoints/cmab_benchmark.pt`, `cmab_master.pt` | trained Q-network weights | – |
| `checkpoints/xgb_tuned_ucs.json` | tuned XGBoost UCS model | – |
| `figures/*.png` | all figures | Figs. 1–13 |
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
| **CMAB (ours)** | **0.624** | **0.545** | **0.584** |

The bandit chose KNN for 40%, Random Forest for 42% and XGBoost for 18% of the masked cells. Per-column scores are in `imputation/benchmark_per_column.csv`.

*Pooled* RMSE treats all 223 cells equally and is the fairer comparison. *Mean of columns* averages the seven per-column RMSEs, so the UCS column, with only 2 masked cells, counts as much as OD600, with 65.

### Prediction of UCS on the imputed dataset

This uses the 1,155-record dataset completed by the bandit (551 cells imputed) and an 80/20 train/test split (`random_state=42`). Values are on the standardised test set.

| Model | RMSE ↓ | MAE ↓ | R² ↑ |
|---|---|---|---|
| Linear regression | 0.814 | 0.362 | 0.277 |
| Lasso (α = 0.01) | 0.817 | 0.360 | 0.272 |
| Ridge | 0.814 | 0.362 | 0.276 |
| Decision tree | 0.616 | 0.212 | 0.586 |
| AdaBoost | 0.688 | 0.471 | 0.483 |
| Neural network (128-64-16) | 0.585 | 0.244 | 0.627 |
| Random forest | 0.552 | 0.197 | 0.667 |
| XGBoost + Optuna parameters | 0.518 | 0.212 | 0.707 |
| **XGBoost (default)** | **0.506** | **0.199** | **0.721** |

Tree ensembles do far better than linear models (R² ≈ 0.72 against 0.28), so the UCS response is strongly nonlinear.

The "Optuna" row uses the parameters found by the original search, which ran on an earlier imputed dataset. That's why it doesn't beat default XGBoost here. Run `--tune` to search again on this dataset.

By mean |SHAP| of the tuned model, the most important features are calcite content (FCaCO₃, 46%), OD600 (16%), Cu (13%), D50 (11%), Mu (9%) and Mca (5%). The permutation importances in `downstream/permutation_importance.csv` give the same top feature.

Downstream scores depend on which values were imputed, so they inherit the run-to-run variation described below. For example, on the original notebook's imputed dataset, the notebook reports R² 0.684 for default XGBoost and 0.745 for the tuned one.

## Reproducibility

- **Seeds.** Python, NumPy and PyTorch are seeded with 42 (`cmab_impute.seed.set_seed`). Every scikit-learn and XGBoost estimator, data shuffle and the bandit's ε-greedy draws use explicit seeds. PyTorch runs with `use_deterministic_algorithms(True)`.
- **Benchmark mask.** The exact mask is shipped in `data/processed/benchmark_mask.csv`. See [`data/README.md`](data/README.md) for why it can't be regenerated bit-for-bit from the seed on every CPU.
- **Determinism on one machine.** Run twice on the same machine, the pipeline gives identical results. The Random Forest arm is kept single-threaded on purpose: with several threads, the trees' predictions are summed in a different order on each run.

### Expect slightly different numbers on a different machine

The CMAB results are **not bit-for-bit reproducible across machines**, and its exact score varies within a narrow band. These are three runs of identical code, data, seeds and hyperparameters:

| Run | Machine | CMAB RMSE (mean of columns) | Best baseline (RF, mean of columns) |
|---|---|---|---|
| Original notebook (`archive/notebooks/imputation_notebook.ipynb`) | Google Colab | 0.574 | 0.648 |
| Earlier notebook, same configuration | Google Colab, another session | 0.555 | 0.648 |
| `results/final/` | Linux x86-64 (Docker) | 0.584 | 0.648 |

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
- **Runtime and hardware.** The run in `results/final/` took 1 h 52 min in Docker (`linux/amd64`, emulated) on an Apple M1 MacBook Air (8 cores): 57 min for the benchmark bandit, 52 min for the master bandit, and under a minute for everything else. Nearly all the time goes into refitting the three imputers at each of the ~3,700 bandit steps. Natively on Apple Silicon or a recent x86 CPU it runs about 2.5× faster. `configs/smoke.yaml` runs end to end in about a minute. No GPU is needed.

## Hyperparameter search

[`results/hyperparameter_grid.csv`](results/hyperparameter_grid.csv) lists the six configurations that were tried, with their mean-of-columns RMSE. The pipeline draws them as a parallel-coordinates plot (`figures/hyperparameter_parallel_coordinates.png`). The earlier configurations were single, unseeded runs. The final configuration is `configs/final.yaml`.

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

The full reference list is in the paper. The optional GAIN baseline uses the authors' reference implementation: J. Yoon, J. Jordon and M. van der Schaar, "GAIN: Missing Data Imputation using Generative Adversarial Nets", *ICML* 2018.

## License

Code: [MIT](LICENSE). Data: CC BY 4.0 (see [`data/README.md`](data/README.md)).
