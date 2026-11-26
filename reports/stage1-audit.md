# Stage 1 audit and benchmark

Audit date 26 November 2026. Stage 1 remediation began in a three-file local archive without Git metadata.

## Original inventory and backup

The complete original tree contained the root and `data/` directories and three files. The inventory below records every original file before changes.

| Original path | Bytes | SHA-256 |
|---|---:|---|
| `README.md` | 3,365 | `c8a6da87de73e21d9997e68e594a84c1a48901da56c5426df43c34e9c6b6e3db` |
| `Untitled15 (2).ipynb` | 1,254,502 | `1a2e787e80eea3861d7a2504e492bb2c0495a77efc541088f150f6e069b5932f` |
| `data/Ecommerce Customers` | 87,360 | `86346cd9d5f4082cc9f489c4f837f154cfe365ec71fc822eda9ea4103461f3d8` |

Before editing the project, a complete backup was copied to `../Ecommerce_Regression_Model-stage1-original-backup/original/`, outside the active project, under a directory with mode `0700`. The original and backup agreed on all relative paths, directory names, and SHA-256 digests. The backup root contains `SHA256SUMS`. All three checks passed again during the final audit. The retained raw CSV and legacy notebook in the active tree were also compared byte-for-byte with their backup copies using `cmp`.

## Original notebook and findings

The original README described the regression exercise, displayed external badges and author information, and asserted minutes for average session length and a dollar-denominated target without citing a source. The notebook contained 60 cells (27 markdown and 33 code, including a final empty cell). Audit covered cell sources, metadata, saved text, HTML and Colab payloads, and all eight plotted outputs.

The notebook loads the extensionless CSV with a working-directory-relative path. It displays sample rows, checks shape and data types, and summarizes the numeric columns. Its numeric exploration includes website and app joint plots, a pairplot, and a membership regression plot using all 500 rows before splitting. It builds an ordered four-column predictor matrix, separates the target, shuffles a 70/30 train/test split with seed `42`, and fits scikit-learn `LinearRegression` to 350 rows. The saved coefficients in predictor order were approximately 25.7243, 38.5971, 0.4591, and 61.6747, with intercept −1050.6537. It displays predictions, actual-versus-predicted, residual values, a residual histogram, and a normal Q–Q plot.

For its 150 test rows the notebook saved MAE **8.4261**, MSE **103.9155**, and RMSE **10.1939**. These numbers were read from a saved output and are historical. No historical training run was used to validate them. The new holdout has 32 rows in common with the historical test split, and the old exploration used all rows, so the stage 1 holdout measures performance within this known file under the new protocol.

The initial workflow had no baseline, development CV, fold variability, saved split indices, dependency pins, machine-readable results, input validation, or tests. Its relative load path omitted the actual `data/` directory. The saved cell execution counts were out of order. The histogram and Q–Q plot did not directly examine error versus fitted values, changes in error variance, or training-point influence. The original row preview preserved personal-looking identifiers in three output representations. The initial remediation was to preserve the source privately, use an identifier-free modeling loader, fix the candidate and split protocol before scoring, produce diagnostics that answer specific modeling questions, and share the pipeline between the command line and the new notebook.

## Provenance, licensing, and privacy

The dataset’s title, exact schema, matching numeric examples, and summary statistics associate the file with the linear regression exercise in José Portilla and Pierian Training’s *Python for Data Science and Machine Learning Bootcamp*. The official course listing confirms the instructor and course, while the exercise reproduction establishes the likely instructional context. The reproduction describes its example as fictional. The origin of this exact file, its generation method, its contributors, and the authenticity of each personal-looking value could not be independently established. [Official course listing](https://www.udemy.com/course/python-for-data-science-and-machine-learning-bootcamp/) · [Exercise reproduction](https://amete.github.io/DataSciencePortfolio/Udemy/Python-DS-and-ML-Bootcamp/Linear_Regression_Project.html)

A third-party dataset card labels its upload Apache-2.0 and gives a US-dollar unit. The card does not establish the uploader’s authority over this file or provide a chain of rights to the original dataset. There was no license or provenance file in the supplied project, and no rights-bearing original release or reliable target-unit documentation was located. Redistribution rights and the currency therefore remain unverified. [Third-party dataset card](https://huggingface.co/datasets/Srikanth-Karthi/ecommerce-predictor-data#dataset-description)

`Email` and `Address` each have 500 distinct values. Raw CSV examples, table previews, rendered notebooks, copied output, and Git history can expose them. The original notebook was retained under `notebooks/legacy/`, which is ignored along with the raw CSV and generated model. Stage 1.1 removes the tracked CSV and root notebook from the current tree. Older Git commits still contain both files. The modeling loader returns only the five numeric columns. Benchmark metrics, plots, and new notebook output omit identifiers. The split manifest contains zero-based row positions for reproducibility and can be joined back to the local CSV by someone with access to it.

## Dataset quality and feature contract

The parser read 500 data records and eight columns. `Email`, `Address`, and `Avatar` are text. The remaining five columns are finite `float64` values. All eight columns had zero missing values, including blank and common missing-value markers. There were zero duplicate complete rows and zero duplicate four-predictor vectors, counting extra occurrences beyond the first. There were no zero or negative numeric values.

`Avatar` contains 138 color labels. Sixteen labels occur once, and the most frequent label occurs seven times. Its meaning and availability at prediction time are undocumented. Sparse color groups and an absence of a defensible relationship to the task motivated exclusion before model comparison. The identifier fields were excluded for privacy and because the task uses behavior and membership measures.

| Column | Role and unit |
|---|---|
| `Avg. Session Length` | Predictor. Average length of in-store styling sessions. Unit unspecified in the available exercise instructions. |
| `Time on App` | Predictor. Average time on app in minutes. |
| `Time on Website` | Predictor. Average time on website in minutes. |
| `Length of Membership` | Predictor. Membership duration in years. |
| `Yearly Amount Spent` | Outcome. The label denotes annual spending. Currency and monetary units are unverified. |

Predictor order follows this table. The exercise reproduction supplies the app, website and membership units. Averaging windows and their alignment with the target are undocumented. The intended task is to estimate the recorded annual spending outcome from one four-feature record under the dataset’s conditions. [Exercise definitions](https://amete.github.io/DataSciencePortfolio/Udemy/Python-DS-and-ML-Bootcamp/Linear_Regression_Project.html#Get-the-Data)

| Numeric column | Min | Q1 | Median | Q3 | Max | Mean | SD | Skew | IQR flags low / high |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Avg. Session Length | 29.53 | 32.34 | 33.08 | 33.71 | 36.14 | 33.05 | 0.99 | −0.03 | 1 / 2 |
| Time on App | 8.51 | 11.39 | 11.98 | 12.75 | 15.13 | 12.05 | 0.99 | −0.09 | 3 / 1 |
| Time on Website | 33.91 | 36.35 | 37.07 | 37.72 | 40.01 | 37.06 | 1.01 | 0.01 | 1 / 1 |
| Length of Membership | 0.27 | 2.93 | 3.53 | 4.13 | 6.92 | 3.53 | 1.00 | −0.11 | 7 / 5 |
| Yearly Amount Spent | 256.67 | 445.04 | 498.89 | 549.31 | 765.52 | 499.31 | 79.31 | 0.03 | 4 / 5 |

The numeric columns have low marginal skew. Ten equal-width target bins from 256.67 to 765.52 had counts 7, 14, 42, 86, 137, 116, 63, 23, 9, and 3, consistent with a roughly symmetric, single-peaked distribution and sparse tails. The IQR flags use the conventional 1.5 × IQR fences. Membership produced the most flags (12), with values spanning 0.27–6.92 years. The target had nine flagged values. All rows were retained because the flags alone provide no evidence of measurement errors.

Whole-file Pearson correlations are descriptive. They did not drive predictor selection or tuning.

| Variable | Session | App | Website | Membership | Spending |
|---|---:|---:|---:|---:|---:|
| Session | 1.000 | −0.028 | −0.035 | 0.060 | 0.355 |
| App | −0.028 | 1.000 | 0.082 | 0.029 | 0.499 |
| Website | −0.035 | 0.082 | 1.000 | −0.048 | −0.003 |
| Membership | 0.060 | 0.029 | −0.048 | 1.000 | 0.809 |
| Spending | 0.355 | 0.499 | −0.003 | 0.809 | 1.000 |

Membership has the strongest marginal association with spending. Website time has almost zero marginal correlation. Predictor pairs have absolute correlations at or below 0.083. These associations are descriptive, and the protocol retains all four predefined predictors.

## Benchmark protocol and results

The split and scoring rule were defined in code before benchmark execution. The file was shuffled once using seed `2026` into 400 development and 100 holdout rows. Five shuffled development folds used seed `1729`, yielding 320 training and 80 validation records per fold. The candidates were a mean dummy, unscaled OLS, Ridge with fold-local standardization and `alpha=1.0`, and a forest with 200 trees, minimum leaf size 2, and seed `31415`. The forest offers a fixed nonlinear comparator. No hyperparameter search was run. CV uses cloned pipelines and the same folds for all candidates. Mean CV RMSE was the declared selection criterion, with candidate order used for exact ties. The [split manifest](benchmark/split_indices.json) lists original data record positions for development, holdout, and every fold. Repeated predictor vectors in replacement files require a separate group-aware split protocol.

| Pipeline | CV RMSE mean ± sample SD | CV MAE mean ± sample SD | CV R² mean ± sample SD |
|---|---:|---:|---:|
| Mean DummyRegressor | 78.1016 ± 5.8339 | 61.8187 ± 5.0544 | −0.01957 ± 0.01066 |
| **LinearRegression** | **10.0356 ± 0.4032** | **7.9327 ± 0.5256** | **0.98286 ± 0.00350** |
| Ridge | 10.0398 ± 0.4034 | 7.9334 ± 0.5347 | 0.98286 ± 0.00346 |
| RandomForestRegressor | 20.3995 ± 2.1265 | 15.4229 ± 1.6224 | 0.93039 ± 0.00743 |

| Pipeline | Fold 1 RMSE | Fold 2 RMSE | Fold 3 RMSE | Fold 4 RMSE | Fold 5 RMSE |
|---|---:|---:|---:|---:|---:|
| Mean DummyRegressor | 68.4455 | 78.8279 | 83.7098 | 78.1188 | 81.4059 |
| LinearRegression | 10.3291 | 9.5368 | 10.4521 | 9.6856 | 10.1747 |
| Ridge | 10.3153 | 9.5332 | 10.4257 | 9.6818 | 10.2430 |
| RandomForestRegressor | 18.0389 | 20.6477 | 22.8033 | 18.4325 | 22.0750 |

Linear Regression was selected. The difference of 0.0042 in mean RMSE between the two linear models is small relative to fold variability. The selected pipeline and the dummy were refit on all 400 development rows. Each produced one set of final holdout predictions. Diagnostics and verification reused the fixed protocol without changing model choice or settings. [All metrics by fold](benchmark/metrics.json)

| Final holdout, n = 100 | MAE | MSE | RMSE | R² |
|---|---:|---:|---:|---:|
| LinearRegression | **8.1995** | **101.7664** | **10.0879** | **0.98546** |
| Mean DummyRegressor | 62.7402 | 7060.1670 | 84.0248 | −0.00884 |

MAE describes the typical error magnitude as an average absolute difference on the original recorded scale. MSE is the mean squared difference on the squared scale, emphasizing large errors. RMSE restores the original recorded scale while retaining that emphasis. R² compares squared prediction error with the error from the evaluation-set mean. The dummy predicts the development-set mean, so its R² can be negative. Holdout RMSE was 10.09 for the selected pipeline and 84.02 for the mean dummy on the same rows.

## Residual diagnostics

![Four holdout regression diagnostic panels](benchmark/diagnostics.png)

Holdout residuals are actual minus predicted. Their mean was −0.93, their median was −3.06, and their sample standard deviation was 10.10. The model overpredicted 58 cases and underpredicted 42. Absolute error had median 6.14, 90th percentile 17.18, and maximum 28.33. The largest overprediction and underprediction had magnitudes of 28.33 and 24.37, respectively.

| Predicted-value quartile | n | Mean residual | Residual SD | MAE |
|---|---:|---:|---:|---:|
| 1, lowest | 25 | −1.11 | 10.48 | 8.09 |
| 2 | 25 | −0.94 | 9.90 | 8.11 |
| 3 | 25 | 1.47 | 10.56 | 8.83 |
| 4, highest | 25 | −3.15 | 9.48 | 7.77 |

The actual-versus-predicted panel tracks the identity line. The residual panel shows a few larger errors and mild overprediction in the highest quartile, with no clear monotone residual trend, curvature, or systematic widening. On the development OLS fit, the Koenker variant of the Breusch–Pagan test regressed squared residuals on the four predictors with an intercept. Its LM statistic was 5.554 with 4 degrees of freedom and `p=0.235`. The similar quartile spreads and this test give limited evidence of variance changes in the patterns examined. Sparse extremes and the test’s scope leave other variance patterns possible.

The holdout histogram is centered near zero with slight asymmetry. Skewness is 0.085 and excess kurtosis is −0.004. The Q–Q points mostly follow the reference line, with departures near the center and in the lower tail. This is consistent with a roughly normal-shaped error distribution on this split. The graph and descriptive statistics cannot establish a normality assumption.

Influence was assessed on the development fit only. With design rank 5 including the intercept, 21 observations exceeded the heuristic leverage threshold `2p/n = 0.025` and the largest leverage was 0.0469. Cook’s distance flagged 23 observations at `4/n = 0.010`, with maximum 0.0347. One development-only refit omitting the largest-Cook’s-distance row changed development fitted values by 0.163 on average and 0.899 at most. These are screening thresholds. The sensitivity check suggests limited dependence on that single observation, and all rows were used for the final model fit. The observed patterns support an approximately linear conditional mean as an educational working model. Independence, predictor timing, and external validity remain unverified.

## Verification

A fresh virtual environment installed the pinned direct dependencies from PyPI. `pip check` found no broken requirements. The final runs used Python 3.12.10 on macOS x86_64. Package versions appear in [metrics.json](benchmark/metrics.json).

All 10 automated tests passed. They cover schema and malformed records, missing and nonfinite inputs, target separation and feature order, privacy of aggregate audit output, undefined summaries, duplicate-vector handling, fixed splits, fold-local scaling, candidate training, saved pipeline validation, prediction shape and finiteness, and inference. The standalone CLI returned 493.9952415943112 on the invented example. Comparing raw-record inference with batched predictions from the saved pipeline over all 100 holdout records gave a maximum absolute difference of 2.27 × 10⁻¹³.

Two final benchmark invocations in separate processes produced byte-identical metrics, split indices, plots, and saved pipelines. During an initial comparison the descriptive Q–Q correlation differed by about 2.2 × 10⁻¹⁶. The report now records it to 12 decimal places. CV scores, holdout metrics, model choice, figure, and pipeline were identical even in the initial comparison.

| Artifact | SHA-256 in both final runs |
|---|---|
| `reports/benchmark/metrics.json` | `2345c293bd3890a369a9d7930cc5ab407d2b1fbe21c1619bcbd6cd0995259bc9` |
| `reports/benchmark/split_indices.json` | `af52bc211aa6c3e87ed3bf99675463514d8395dd4c8f84503179504b3199ea8c` |
| `reports/benchmark/diagnostics.png` | `1e11421b75f123faa5a31a9450318c895e07e8bba36809e080c17a310e7eb06c` |
| `models/selected_pipeline.joblib` | `4d4b0903fca7743f347096c5fa626f723f4d30459bd30186866dd8c966aa42a1` |

All five code cells in the new notebook executed successfully using an in-process IPython kernel. The executed verification copy validated against the notebook format and rendered the diagnostic figure. The sandbox blocked the usual separate kernel's socket binds, and automatic approval review declined the socket-enabled retry because its usage limit had been reached. The working notebook is saved with cleared outputs.

A privacy scan checked project documentation, source, tests, benchmark artifacts, and the executed notebook against the original email strings and address lines of eight or more characters. It found no matches. Local Markdown links resolved, and a scratch Git repository confirmed the ignore rules for the raw CSV, archived notebook, and generated model.

### Audit and verification commands

The commands below use the actual scratch directory created for this audit. Run project commands from the repository root.

```sh
verify_dir=/private/tmp/ecommerce-stage1-verify.1QHfV6
python3 -m venv "$verify_dir/venv"
"$verify_dir/venv/bin/python" -m pip --isolated install --disable-pip-version-check --no-cache-dir --index-url https://pypi.org/simple --retries 1 -r requirements.txt
"$verify_dir/venv/bin/python" -m pip check
"$verify_dir/venv/bin/python" -m src.data > "$verify_dir/data-audit.json"
MPLCONFIGDIR="$verify_dir/venv-mpl" "$verify_dir/venv/bin/python" -m src.benchmark
MPLCONFIGDIR="$verify_dir/venv-mpl" "$verify_dir/venv/bin/python" -m src.benchmark --output-dir "$verify_dir/final-rerun" --model "$verify_dir/final-rerun/selected_pipeline.joblib"
MPLCONFIGDIR="$verify_dir/mpl" "$verify_dir/venv/bin/python" -m unittest discover -s tests -v
"$verify_dir/venv/bin/python" -m src.inference --features '{"Avg. Session Length":33.0,"Time on App":12.0,"Time on Website":37.0,"Length of Membership":3.5}'
MPLCONFIGDIR="$verify_dir/mpl" IPYTHONDIR="$verify_dir/ipython" "$verify_dir/venv/bin/python" -Xfrozen_modules=off "$verify_dir/verify_notebook.py" "$verify_dir/executed.ipynb"
"$verify_dir/venv/bin/python" "$verify_dir/verify_privacy.py" "$verify_dir/executed.ipynb" "$verify_dir/data-audit.json"

cmp reports/benchmark/metrics.json "$verify_dir/final-rerun/metrics.json"
cmp reports/benchmark/split_indices.json "$verify_dir/final-rerun/split_indices.json"
cmp reports/benchmark/diagnostics.png "$verify_dir/final-rerun/diagnostics.png"
cmp models/selected_pipeline.joblib "$verify_dir/final-rerun/selected_pipeline.joblib"
shasum -a 256 reports/benchmark/metrics.json reports/benchmark/split_indices.json reports/benchmark/diagnostics.png models/selected_pipeline.joblib

(cd ../Ecommerce_Regression_Model-stage1-original-backup/original && shasum -a 256 -c ../SHA256SUMS)
cmp 'notebooks/legacy/Untitled15 (2).ipynb' '../Ecommerce_Regression_Model-stage1-original-backup/original/Untitled15 (2).ipynb'
cmp 'data/Ecommerce Customers' '../Ecommerce_Regression_Model-stage1-original-backup/original/data/Ecommerce Customers'
git init -q "$verify_dir/ignore-check"
cp .gitignore "$verify_dir/ignore-check/.gitignore"
git -C "$verify_dir/ignore-check" check-ignore -v 'data/Ecommerce Customers' 'notebooks/legacy/Untitled15 (2).ipynb' 'models/selected_pipeline.joblib'
```

The backup script used Python’s `shutil.copytree` and `hashlib.sha256` to copy the entire original tree, compare directory and file inventories, and write the checksum manifest. The notebook verification harness used `ipykernel.inprocess.manager.InProcessKernelManager` and `nbformat.validate`. Inference parity used `numpy.testing.assert_allclose`, with absolute tolerance `1e-12` and relative tolerance zero, on record-by-record and batched predictions from the same saved pipeline.

## Files changed

| Status | Paths |
|---|---|
| Modified | `README.md` |
| Added setup and input notes | `.gitignore`, `.python-version`, `requirements.txt`, `data/README.md` |
| Added source | `src/__init__.py`, `src/data.py`, `src/pipelines.py`, `src/benchmark.py`, `src/evaluation.py`, `src/figures.py`, `src/inference.py` |
| Added tests and working notebook | `tests/test_workflow.py`, `notebooks/ecommerce_regression_analysis.ipynb` |
| Added reports | `reports/stage1-audit.md`, `reports/benchmark/metrics.json`, `reports/benchmark/split_indices.json`, `reports/benchmark/diagnostics.png` |
| Generated and ignored | `models/selected_pipeline.joblib` |
| Retained and ignored | `data/Ecommerce Customers`, `notebooks/legacy/Untitled15 (2).ipynb` (moved from the root with all saved outputs intact) |
| Retained outside project | Original directory tree and `SHA256SUMS` in the private backup |

## Remaining limitations

This project measures performance on a single random split of a small, previously explored instructional dataset. Its sampling and identity structure, measurement windows, and predictor availability before spending are unknown. An evaluation designed to support future forecasts would require documented timestamps, grouping when applicable, and a future or independent sample. The results are associational and give no evidence of the impact of changing customer behavior or website or app design. The file’s provenance, origin rights, and monetary units remain unresolved. Exact binary reproducibility was demonstrated in one environment. Hardware, numerical libraries, and font selection may affect cross-environment results.
