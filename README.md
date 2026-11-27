# Ecommerce customer spending regression

This educational project estimates the recorded **Yearly Amount Spent** from four numeric customer measures. It compares four regression pipelines on development folds and evaluates the selected pipeline and a mean baseline on a reserved holdout.

## Data and feature contract

The local `data/Ecommerce Customers` file is a CSV with 500 rows and eight columns. Its schema and summary statistics match copies of the linear regression exercise associated with José Portilla and Pierian Training’s *Python for Data Science and Machine Learning Bootcamp*. The official course listing establishes course attribution. The exercise reproduction supplies the feature definitions below. [Official course listing](https://www.udemy.com/course/python-for-data-science-and-machine-learning-bootcamp/) · [Exercise reproduction](https://amete.github.io/DataSciencePortfolio/Udemy/Python-DS-and-ML-Bootcamp/Linear_Regression_Project.html#Get-the-Data)

| Required order | Predictor | Meaning and supported unit |
|---:|---|---|
| 1 | `Avg. Session Length` | Average length of in-store styling sessions. The exercise leaves the unit unspecified. |
| 2 | `Time on App` | Average time on the app, in minutes. |
| 3 | `Time on Website` | Average time on the website, in minutes. |
| 4 | `Length of Membership` | Membership duration, in years. |

The target is `Yearly Amount Spent`. Its monetary unit and currency are unverified. `Email` and `Address` are personal-looking identifiers with no role in this prediction task. `Avatar` has 138 color labels, a maximum of seven observations per label, and no documented link to spending or measurement process that justifies encoding it here.

The original data creator, collection method, redistribution rights, and whether this exact file was generated synthetically remain unverified. Use a local copy you are authorized to access. Git ignores the raw input and the archived notebook. Both were removed from the published history reachable through `main`. See the provenance evidence and input checksum in the [Stage 1 audit](reports/stage1-audit.md).

## Setup and reproduction

From the repository root with Python 3.12.10, place the local CSV at `data/Ecommerce Customers` or pass `--data /path/to/input.csv`.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m src.data
python -m src.benchmark
python -m unittest discover -s tests -v
```

The benchmark writes [metrics and per-fold scores](reports/benchmark/metrics.json), [split and fold indices](reports/benchmark/split_indices.json), [diagnostic plots](reports/benchmark/diagnostics.png), and a local `models/selected_pipeline.joblib`. The [analysis notebook](notebooks/ecommerce_regression_analysis.ipynb) calls the same benchmark in a temporary directory. Run its cells from a notebook editor with the project environment as the Python kernel. To check repeatability from separate processes on the same environment, run:

```sh
repro_dir="$(mktemp -d)"
python -m src.benchmark --output-dir "$repro_dir" --model "$repro_dir/selected_pipeline.joblib"
cmp reports/benchmark/metrics.json "$repro_dir/metrics.json"
cmp reports/benchmark/split_indices.json "$repro_dir/split_indices.json"
cmp reports/benchmark/diagnostics.png "$repro_dir/diagnostics.png"
cmp models/selected_pipeline.joblib "$repro_dir/selected_pipeline.joblib"
```

The generated model is ignored by Git. Recreate it with the pinned dependencies and load the artifact made by your own run. Exact file hashes can vary across environments with different numerical libraries, dependencies, or fonts.

## Stage 1 benchmark methodology and results

A shuffled 80/20 split with seed `2026` assigns 400 rows to development and 100 to the holdout. The four fixed candidates share five shuffled development folds with seed `1729`. Ridge uses fold-local standardization and `alpha=1.0`. The forest uses 200 trees, a minimum of two observations per leaf, and seed `31415`. Cross-validation fits each pipeline from scratch per fold. The lowest mean CV RMSE determines the winner, with candidate order used for exact ties. The winner and mean dummy are fit on all 400 development rows and evaluated once each on the holdout.

| Pipeline | CV RMSE mean ± SD | CV MAE mean ± SD | CV R² mean ± SD |
|---|---:|---:|---:|
| Mean DummyRegressor | 78.1016 ± 5.8339 | 61.8187 ± 5.0544 | −0.01957 ± 0.01066 |
| **LinearRegression** | **10.0356 ± 0.4032** | **7.9327 ± 0.5256** | **0.98286 ± 0.00350** |
| Ridge | 10.0398 ± 0.4034 | 7.9334 ± 0.5347 | 0.98286 ± 0.00346 |
| RandomForestRegressor | 20.3995 ± 2.1265 | 15.4229 ± 1.6224 | 0.93039 ± 0.00743 |

SD is the sample standard deviation across folds. Linear Regression won by about 0.0042 RMSE over Ridge, a small difference relative to fold variability.

| Final holdout | MAE | MSE | RMSE | R² |
|---|---:|---:|---:|---:|
| LinearRegression | **8.1995** | **101.7664** | **10.0879** | **0.98546** |
| Mean DummyRegressor | 62.7402 | 7060.1670 | 84.0248 | −0.00884 |

MAE is the mean absolute error in the target’s recorded scale. MSE averages squared errors on the squared scale and gives large errors more weight. RMSE is the square root of MSE and returns to the target’s scale. R² is the proportional reduction in squared error relative to using the evaluation set’s mean target. The dummy uses the development mean, which can yield negative holdout R².

The original notebook saved MAE **8.4261**, MSE **103.9155**, and RMSE **10.1939** using a 70/30 split with seed `42`. These are historical saved outputs. The new benchmark uses a different split and comparisons between the two sets of numbers do not measure improvement.

## Stage 1 residual diagnostics

![Holdout actual versus predicted, residuals versus predicted, residual histogram, and normal Q–Q plot](reports/benchmark/diagnostics.png)

The holdout median absolute error was 6.14 and its 90th percentile was 17.18. Residuals (actual minus predicted) averaged −0.93, indicating slight overprediction on this split. There was no strong curvature or widening in the residual scatter. The highest prediction quartile averaged −3.15 residual, and residual standard deviations across quartiles ranged from 9.48 to 10.56. The Q–Q plot roughly follows the normal reference with deviations around the center and at the lower extreme. This provides a visual check on shape only.

The development Koenker–Breusch–Pagan test gave `p=0.235`. Cook’s distance flagged 23 observations at the exploratory `4/n` threshold. Removing the largest-Cook’s-distance observation for a development-only sensitivity check shifted fitted predictions by at most 0.90. See the [audit](reports/stage1-audit.md#residual-diagnostics) for details.

## Stage 2 robustness audit

On the frozen 100-row holdout, 95% paired bootstrap intervals were **[7.067594, 9.384611]** for MAE, **[8.700468, 11.443004]** for RMSE, and **[0.977917, 0.990081]** for R². They describe resampling uncertainty for the frozen predictions within this holdout.

On the 400 development rows, Linear Regression and Ridge had nearly identical scores across repeated cross-validation. Membership, app time, and session length had positive slopes in all five original folds for both models. The smaller website-time slope changed sign. A separate OLS split-conformal model calibrated on development rows produced nominal 90% prediction intervals with **83/100** empirical holdout coverage and average width **27.093427** in the target’s recorded units. The sample cannot establish reliable real-world coverage. [Stage 2 methods and results](reports/stage2-robustness.md) · [Full-precision results](reports/stage2/robustness.json)

Run the audit with the authorized CSV, the pinned environment, and the checksum-matching local Stage 1 model.

```sh
python -m src.robustness
```

If you need to recreate the local model, run the Stage 1 benchmark into a scratch directory as shown above, then pass `--model "$repro_dir/selected_pipeline.joblib"`. The audit requires the exact frozen model checksum. See the report for the two-process reproducibility commands.

## Inference

Pass one JSON object with all four keys in the displayed order and finite numeric values. The example uses invented inputs.

```sh
python -m src.inference --features '{"Avg. Session Length":33.0,"Time on App":12.0,"Time on Website":37.0,"Length of Membership":3.5}'
```

The response is approximately `{"Yearly Amount Spent": 493.99524}` in the dataset’s recorded scale. Use `--model` to read a different locally generated pipeline.

## Limitations

The result describes a random split from one small and previously explored dataset. Customer grouping, observation dates, predictor measurement windows, currency, and sampling are undocumented. The study cannot establish whether the features were available before the recorded spending, whether observations are independent, or whether performance transfers to a future cohort. This is an educational estimate of the recorded outcome. Revenue impacts and causal effects of app or website use are outside the evidence here.

Original educational analysis by Behruz Maxmudov. [Original repository](https://github.com/BehruzMaxmudov1203/Ecommerce_Regression_Model)
