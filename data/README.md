# Data

## `raw/micp_raw.xlsx`: the input

The MICP (microbially induced calcite precipitation) dataset compiled from 105 published laboratory studies, listed in [`SOURCES.md`](SOURCES.md). One sheet of 1,155 rows × 7 variables with **551 missing cells**:

| Column | Meaning | Unit | Missing |
|---|---|---|---|
| `D50` | median particle size of the soil | mm | 131 |
| `Cu` | coefficient of uniformity | – | 109 |
| `OD600` | bacterial optical density at 600 nm | – | 152 |
| `Mu` | urea concentration | mol/L | 32 |
| `Mca` | calcium concentration | mol/L | 33 |
| `FCaCO3` | calcite content | % | 87 |
| `UCS` | unconfined compressive strength (prediction target) | kPa | 7 |

Rows 0–752 (block **A**) are complete records. Rows 753–1154 (block **B**) are the 402 rows from studies that report only some variables: 284 of them have at least one gap, and 5 of these are completely empty.

Two cells contain typos and are read as missing (`Mca` = `0..8` and `FCaCO3` = `" "`). That is why `Mca` and `FCaCO3` have one more gap each than the Excel file seems to show. This happens in `cmab_impute.data.load_raw`, and the raw file is left unedited.

## `processed/benchmark_mask.csv`: the masked benchmark

To measure imputation error, the method is evaluated on a sub-sample whose true values are known:

1. Shuffle A and B (`random_state=42`).
2. Take the 118 complete records of B and copy the row-wise missingness patterns of B's 284 incomplete records onto them, in proportion to how often each pattern occurs (`transfer_missingness_patterns`, seed 42).
3. Add `int(753 × 0.29353) = 221` complete records sampled from A, so that the complete-to-incomplete ratio matches B.
4. Shuffle the 339 records (`random_state=42`).

The result has 339 records with **223 masked cells** (about 9.4% of the cells). The ground truth is the same 339 records before masking. Both are written to `results/final/data/` on every run.

`benchmark_mask.csv` holds that exact mask (1 = cell removed), with rows in the order of the shuffled benchmark. It's shipped because step 2 sorts patterns by frequency, and patterns with equal frequency were ordered by NumPy's *unstable* sort. That order differs between x86 and ARM CPUs, so on a different machine the same seed would mask different cells. The shipped mask was recovered as the only one of the 576 possible tie orders that reproduces all 12 Levene and Welch statistics printed in the original notebook. With it, the mean, median and mode baselines match the original run to six decimals on any CPU. To generate a fresh mask instead, set `data.benchmark_mask_path: null`. The code then breaks ties by first appearance, which gives the same result on every platform.

## `reference/micp_imputed_cmab_notebook.xlsx`: reference output

The completed 1,155 × 7 dataset produced by the original Colab notebook (`archive/notebooks/imputation_notebook.ipynb`), and the input of `archive/notebooks/models_notebook.ipynb`. The pipeline compares its own imputed dataset with this file and records the difference in `results/<run>/summary.json` (`reference_check`).

## `dormant/`: earlier files, not used by the code

Kept for provenance only.

| File | Original name | What it is |
|---|---|---|
| `book1_402_records_9_features.xlsx` | `Book1.xlsx` | An early, complete 402-record compilation with two more variables (`e0`, `UA`). |
| `imputed_dataset_v0.xlsx` | `Imputed Dataset.xlsx` | Output of an earlier imputation run. |
| `final_imputed_dataset_v1.xlsx` | `Final Imputed Dataset.xlsx` | Output of an earlier CMAB configuration. The linear-model and Random Forest rows of the manuscript's Table 2 match this file, not the final one. |

## License

The compiled dataset is released under CC BY 4.0. Please cite the paper (see the main README) and the original studies the records come from ([`SOURCES.md`](SOURCES.md)).
