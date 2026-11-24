# Implementation notes

This page lists where the code differs from, or adds detail to, the method description in the paper, and where it differs from the original Colab notebooks in `archive/notebooks/`. Where an alternative is easy to switch on, the config key is given. The variants are compared in the Ablations section of the README.

## Bandit

1. **Filling gaps in the context (follows the paper).** When a record has other gaps, each is filled with the mean of *its own* column (`cmab.missing_feature_fill: own_column_mean`). The original notebook filled them with the mean of the *column being imputed* (`target_column_mean`, used in `configs/ablations/original_notebook.yaml`).
2. **Dropout.** The network applies dropout after the first hidden layer only (`cmab.dropout_layers: first`). Adding dropout after the second hidden layer as well (`configs/ablations/dropout_all_layers.yaml`) made the bandit worse than the Random Forest baseline (pooled RMSE 0.647 against 0.644). The other hyperparameters were tuned with dropout after the first layer only.
3. **Ranking loss (follows the paper).** The hinge `max(0, m + Q_j − Q_i)` is averaged over every arm pair with `R_i > R_j`, as in Eq. 3 (`cmab.ranking_pairs: all`). The original notebook counted only pairs already in the wrong order (`Q_j > Q_i`) and averaged over those (`configs/ablations/ranking_violated_pairs.yaml`).
4. **Regret loss.** `a_chosen` is the arm with the highest Q-value, not the arm drawn by the ε-greedy policy. This matches the paper's definition.
5. **Optimisation steps and clipping.** Each episode performs 3 Adam steps on the full batch of that episode's contexts, with gradient-norm clipping at 0.3. The original parallel-coordinates figure of the hyperparameter search showed "no value" for these two settings in the optimal run. `results/hyperparameter_grid.csv` and `cmab_impute/hyperparameter_figure.py` use the values that were actually used.
6. **Failed arms.** If an imputer raises an error, the original code gives that arm reward 0, which is the best possible reward. This never happened in the runs in `results/` (it would appear as a `WARNING` in `run.log`).
7. **Training pool.** Cells used for training are removed from the pool once they've been used, so the 30 episodes see 1,440 different observed cells. Each episode starts again from the unmodified dataset.
8. **Reusing predictions.** The chosen arm's estimate is taken from the all-arm evaluation rather than refitting the imputer. The fits are seeded and deterministic, so the value is identical. This saves a quarter of the runtime.

## Evaluation

9. **Two ways to aggregate RMSE.** The bandit's headline RMSE (0.549) is the *mean of the per-column RMSEs*; the baseline RMSEs (e.g. 0.644 for Random Forest) are *pooled over all masked cells*. The pipeline reports both aggregations for every method in `imputation/benchmark_summary.csv`: pooled, the bandit scores 0.608; as a mean of columns, Random Forest scores 0.648. The bandit is ahead under either aggregation.
10. **Dataset size.** The data file has 1,155 rows and 551 missing cells, all filled by the bandit; 5 rows are completely empty. `data.drop_empty_records: true` would leave those rows out after imputation. Two typos are read as missing (see `data/README.md`).

## Baselines and downstream models

11. **GAIN.** The notebook's GAIN cell uses batch size 32 and 500 iterations, but its result row is labelled "GAIN64/2500". It also standardises the GAIN output with a scaler refitted on the imputed data. `scripts/run_gain_baseline.py` scores GAIN in the same standardised space as every other method.
12. **Optuna.** The original search was unseeded, so it can't be repeated exactly. The pipeline uses the best parameters it found (`downstream.xgb_tuned_params`). `--tune` re-runs a seeded search.
13. **Downstream input.** The downstream models are trained on the dataset imputed in the same run (`data/micp_imputed_cmab.csv`), not on a stored file.
14. **Model comparison.** As in the original notebook, the nine UCS models are scored on one seeded 80/20 split (`random_state=42`, `downstream/model_metrics.csv`), which is also used for permutation importance (Random Forest) and SHAP (tuned XGBoost). The dataset is standardised once before splitting. Setting `downstream.cv` (e.g. `{n_splits: 5, n_repeats: 5}`) adds repeated k-fold cross-validation (`model_metrics_cv.csv`, `model_metrics_cv_folds.csv`).

## Platform dependence and run-to-run variation

15. **CPU architecture.** KNN tie-breaking, Random Forest split search and XGBoost histograms give slightly different results on different CPUs. On Linux x86-64 (the Docker image), the baselines match the original Colab notebook to six decimals. On Apple Silicon, they differ in the third or fourth decimal.
16. **The bandit amplifies these differences.** With the original notebook's implementation, two Colab sessions running identical code gave 0.555 and 0.574 (mean-of-columns RMSE), and the Docker image gives 0.584. In every run, the bandit beats every baseline. See "Expect slightly different numbers on a different machine" in the README.
17. **Threads.** With `n_jobs > 1`, scikit-learn's Random Forest sums tree predictions in thread-completion order, which changes the last bit from run to run. The RF arm is therefore single-threaded (`arms.rf.n_jobs: null`), as in the original notebooks. With that, repeated runs on one machine are identical.
