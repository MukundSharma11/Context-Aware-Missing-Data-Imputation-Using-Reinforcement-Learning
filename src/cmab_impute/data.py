"""Loading the MICP dataset and building the masked benchmark subset.

The raw dataset has two blocks. Block A (rows ``[0, split_row)``) contains only
complete records; block B contains every record with a gap. The benchmark is a
sub-sample whose ground truth is fully known and whose missingness pattern is
copied from B, so imputation error can be measured on the artificially masked
cells.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


@dataclass
class BenchmarkData:
    master: pd.DataFrame               # full raw dataset (with real gaps)
    complete: pd.DataFrame             # benchmark ground truth
    incomplete: pd.DataFrame           # benchmark with masked cells
    complete_scaled: pd.DataFrame
    incomplete_scaled: pd.DataFrame
    master_scaled: pd.DataFrame
    master_scaler: StandardScaler


def load_raw(cfg: dict) -> pd.DataFrame:
    dcfg = cfg["data"]
    df = pd.read_excel(dcfg["raw_path"])
    df = df[dcfg["feature_columns"]]
    for col in dcfg.get("numeric_coerce_columns", []):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def transfer_missingness_patterns(df_complete: pd.DataFrame, df_incomplete: pd.DataFrame,
                                  random_state: int = 42) -> pd.DataFrame:
    """Copy the row-wise missingness patterns of ``df_incomplete`` onto ``df_complete``.

    Each pattern is assigned to a share of rows proportional to its frequency in
    ``df_incomplete``; the assignment order is shuffled with ``random_state``.

    Patterns with equal frequency are ordered by first appearance (stable sort), so
    the result does not depend on the CPU. The original run used
    ``value_counts()``, whose tie order comes from NumPy's unstable sort and differs
    between x86 and ARM; its exact mask is shipped in ``data/processed/benchmark_mask.csv``.
    """
    rng = np.random.RandomState(random_state)
    patterns = df_incomplete.isnull().apply(lambda x: "".join(x.astype(int).astype(str)), axis=1)
    pattern_counts = patterns.value_counts(sort=False).sort_values(ascending=False, kind="stable")
    n_incomplete = len(df_incomplete)

    patterns_to_assign: list[str] = []
    for pattern, count in pattern_counts.items():
        target = int(np.round(len(df_complete) * count / n_incomplete))
        patterns_to_assign.extend([pattern] * target)

    # Rounding can leave the list too short or too long.
    while len(patterns_to_assign) < len(df_complete):
        patterns_to_assign.append(pattern_counts.index[0])
    while len(patterns_to_assign) > len(df_complete):
        patterns_to_assign.remove(pattern_counts.index[-1])

    rng.shuffle(patterns_to_assign)

    result = df_complete.copy()
    for row, pattern in enumerate(patterns_to_assign):
        for col, bit in enumerate(pattern):
            if bit == "1" and col < result.shape[1]:
                result.iloc[row, col] = np.nan
    return result


def _scale(fit_on: pd.DataFrame, *frames: pd.DataFrame) -> tuple[StandardScaler, list[pd.DataFrame]]:
    scaler = StandardScaler().fit(fit_on)
    return scaler, [pd.DataFrame(scaler.transform(f), columns=f.columns, index=f.index) for f in frames]


def build_benchmark(df: pd.DataFrame, cfg: dict) -> BenchmarkData:
    dcfg = cfg["data"]
    seed = cfg["seed"]
    split = dcfg["split_row"]

    df_a, df_b = df.iloc[:split, :], df.iloc[split:, :]
    max_rows = dcfg.get("max_rows_per_split")
    if max_rows:
        df_a, df_b = df_a.iloc[:max_rows], df_b.iloc[:max_rows]
        df = pd.concat([df_a, df_b], ignore_index=True)

    df_a = df_a.sample(frac=1, random_state=seed).reset_index(drop=True)
    df_b = df_b.sample(frac=1, random_state=seed).reset_index(drop=True)
    df_b_complete = df_b.dropna()
    df_b_incomplete = df_b[df_b.isna().any(axis=1)]
    df_b_masked = transfer_missingness_patterns(df_b_complete, df_b_incomplete, seed)

    df_a_sample = df_a.sample(n=int(df_a.shape[0] * dcfg["a_sample_fraction"]), random_state=seed)

    complete = pd.concat([df_a_sample, df_b_complete], axis=0, ignore_index=True)
    complete = complete.sample(frac=1, random_state=seed).reset_index(drop=True)
    mask_path = dcfg.get("benchmark_mask_path")
    if mask_path:
        mask = pd.read_csv(mask_path).astype(bool)
        if mask.shape != complete.shape or list(mask.columns) != list(complete.columns):
            raise ValueError(f"{mask_path} has shape {mask.shape}, expected {complete.shape}")
        incomplete = complete.mask(mask)
    else:
        incomplete = pd.concat([df_a_sample, df_b_masked], axis=0, ignore_index=True)
        incomplete = incomplete.sample(frac=1, random_state=seed).reset_index(drop=True)

    _, (complete_scaled, incomplete_scaled) = _scale(complete, complete, incomplete)
    master_scaler, (master_scaled,) = _scale(df, df)

    return BenchmarkData(df, complete, incomplete, complete_scaled, incomplete_scaled,
                         master_scaled, master_scaler)
