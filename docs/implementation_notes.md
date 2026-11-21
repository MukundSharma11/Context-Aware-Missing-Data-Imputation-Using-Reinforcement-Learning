# Implementation notes

This page lists where the code that produced the reported results differs from, or adds detail to, the method description in the paper. The refactored code keeps the original behaviour so that the reported numbers can be reproduced. Where an alternative is easy to switch on, the config key is given.

## Bandit

1. **Filling gaps in the context.** When a record has other gaps, the paper says they are filled with the mean of *their own* column. The original code fills them with the mean of the *column being imputed*. The reported run uses the original behaviour. Set `cmab.missing_feature_fill: own_column_mean` to use the described one.
2. **Dropout.** The paper says each hidden layer is followed by dropout. The network applies dropout after the first hidden layer only (`model.py`).
3. **Ranking loss.** The formula in the paper sums the hinge `max(0, m + Q_j − Q_i)` over every pair with `R_i > R_j`. The code includes only pairs that are already in the wrong order (`Q_j > Q_i`), and averages over those pairs. Correctly ordered pairs that are inside the margin are not penalised.
4. **Regret loss.** `a_chosen` is the arm with the highest Q-value, not the arm drawn by the ε-greedy policy. This matches the paper's definition.
5. **Optimisation steps and clipping.** Each episode performs 3 Adam steps on the full batch of that episode's contexts, with gradient-norm clipping at 0.3. The parallel-coordinates figure of the hyperparameter search showed "no value" for these two settings in the optimal run. `results/hyperparameter_grid.csv` records the values that were actually used.
6. **Failed arms.** If an imputer raises an error, the original code gives that arm reward 0, which is the best possible reward. This never happened in the reported run (it would appear as a `WARNING` in `run.log`).
7. **Training pool.** Cells used for training are removed from the pool once they've been used, so the 30 episodes see 1,440 different observed cells. Each episode starts again from the unmodified dataset.
8. **Reusing predictions.** The chosen arm's estimate is taken from the all-arm evaluation rather than refitting the imputer. The fits are seeded and deterministic, so the value is identical. This saves a quarter of the runtime.

## Evaluation

9. **Two ways to aggregate RMSE.** The notebook reported the bandit's RMSE as the *mean of the per-column RMSEs* (0.574). The baselines it was compared with were scored by RMSE *pooled over all masked cells*. The pipeline now reports both aggregations for every method in `imputation/benchmark_summary.csv`. Only the pooled values are directly comparable with the baseline numbers in the paper.
10. **Arms in the approach section.** One figure of the draft approach section lists the arms as KNN, Mode and Mean. The code and the manuscript text use KNN, Random Forest and XGBoost.
11. **Dataset size.** The manuscript describes 1,211 records with 529 empty cells. The data file has 1,155 records with 551 empty cells, including two typos read as missing (see `data/README.md`).

## Baselines and downstream models

12. **GAIN.** The notebook's GAIN cell uses batch size 32 and 500 iterations, but its result row is labelled "GAIN64/2500". It also standardises the GAIN output with a scaler refitted on the imputed data. `scripts/run_gain_baseline.py` scores GAIN in the same standardised space as every other method.
13. **Optuna.** The original search was unseeded, so it can't be repeated exactly. The pipeline uses the best parameters it found (`downstream.xgb_tuned_params`). `--tune` re-runs a seeded search.
14. **Downstream input.** The downstream models are trained on the dataset imputed in the same run (`data/micp_imputed_cmab.csv`), not on a stored file.

## Reported numbers

15. **Where the manuscript's 0.636 comes from.** It matches the 0.6357 printed by an earlier notebook, which used an older configuration: dropout 0.6, weight decay 5e-4, margin 0.15, α/β 0.85/0.15, 15 episodes and 2 optimisation steps. It doesn't come from the final configuration in `configs/final.yaml`. With the final configuration, the mean-of-columns RMSE is 0.555–0.584 across three runs, and the pooled RMSE is 0.624 in `results/final/`.

## Platform dependence and run-to-run variation

16. **CPU architecture.** KNN tie-breaking, Random Forest split search and XGBoost histograms give slightly different results on different CPUs. On Linux x86-64 (the Docker image), the baselines match the original Colab notebook to six decimals. On Apple Silicon, they differ in the third or fourth decimal.
17. **The bandit amplifies these differences.** Two Colab sessions running identical code gave 0.555 and 0.574 (mean-of-columns RMSE), and the Docker run gives 0.584. In every run, the bandit beats every baseline. See "Expect slightly different numbers on a different machine" in the README.
18. **Threads.** With `n_jobs > 1`, scikit-learn's Random Forest sums tree predictions in thread-completion order, which changes the last bit from run to run. The RF arm is therefore single-threaded (`arms.rf.n_jobs: null`), as in the original notebooks. With that, repeated runs on one machine are identical.
