# Stage 2 statistical robustness audit

Audit date 26 November 2026. This is an educational analysis of 500 observations. The Stage 1 metrics, 400/100 split, five original CV folds, diagnostics, and selected Linear Regression artifact are frozen. Stage 2 checks the input dataset, model, and split against their Stage 1 hashes and reproduces the saved holdout point metrics from the same fitted model. The development analyses use the 400 rows identified by the manifest. The fixed holdout enters the bootstrap and one descriptive evaluation of the conformal procedure. [Stage 1 benchmark](benchmark/metrics.json) · [Frozen split manifest](benchmark/split_indices.json)

Tables round for readability. The aggregate JSON preserves full numerical precision, including individual CV fold scores and coefficient estimates. [Full-precision results](stage2/robustness.json)

## Frozen holdout metric uncertainty

The bootstrap unit is one held-out row's observed target and frozen prediction. Each draw samples 100 pairs with replacement from the 100 rows and recomputes MAE, RMSE, and R² using the same pair indices. The R² denominator uses the mean of the observed targets in that draw. The model stays fixed throughout. NumPy's `default_rng` uses seed `24001`. The intervals are the empirical 2.5th and 97.5th percentiles across 20,000 valid draws.

The algorithm discards a draw for all three metrics when its observed target has zero variance, since R² is undefined for that draw. It samples additional draws until it reaches the requested valid count. A holdout with a constant target fails validation. The observed run had 20,000 valid draws and zero discards.

| Frozen metric | Point estimate | 95% paired percentile interval |
|---|---:|---:|
| MAE | 8.199538 | [7.067594, 9.384611] |
| RMSE | 10.087932 | [8.700468, 11.443004] |
| R² | 0.985458479 | [0.977917417, 0.990080528] |

The intervals describe uncertainty under pair resampling within this fixed holdout. They treat individual rows as the resampling units and leave training, model selection, and splitting fixed. Unobserved customer grouping or dependence would weaken the row-level bootstrap interpretation. External generalization remains untested.

## Coefficient stability on the original development folds

Linear Regression (OLS) and Ridge (`alpha=1.0`) were each fit five times on the original 320-row CV training folds from the split manifest, whose fold seed was `1729`. Ridge's `StandardScaler` was fitted within the corresponding training fold. Original-unit slopes express target units per original feature unit. Ridge slopes in original units were obtained by dividing each fitted slope by its training-fold feature scale. The predictor-standardized tables show target units per one training-fold predictor SD. The target stays in its recorded units in both tables. SD of the slope estimates is the sample SD across five fits.

| Model | Feature | Original-unit mean | SD | Min | Max | Positive / negative / zero |
|---|---|---:|---:|---:|---:|---:|
| OLS | Avg. Session Length | 26.059525 | 0.356067 | 25.558236 | 26.503090 | 5 / 0 / 0 |
| OLS | Time on App | 39.095563 | 0.220748 | 38.844775 | 39.342577 | 5 / 0 / 0 |
| OLS | Time on Website | 0.229393 | 0.219848 | −0.062151 | 0.511604 | 4 / 1 / 0 |
| OLS | Length of Membership | 61.328531 | 0.379886 | 60.747305 | 61.752316 | 5 / 0 / 0 |
| Ridge | Avg. Session Length | 25.973933 | 0.358279 | 25.467152 | 26.416262 | 5 / 0 / 0 |
| Ridge | Time on App | 38.976028 | 0.217828 | 38.727859 | 39.219715 | 5 / 0 / 0 |
| Ridge | Time on Website | 0.231116 | 0.222525 | −0.070385 | 0.511524 | 4 / 1 / 0 |
| Ridge | Length of Membership | 61.143855 | 0.377393 | 60.566468 | 61.565949 | 5 / 0 / 0 |

| Model | Feature | Predictor-standardized mean | SD | Min | Max |
|---|---|---:|---:|---:|---:|
| OLS | Avg. Session Length | 25.700171 | 0.571079 | 24.874366 | 26.345928 |
| OLS | Time on App | 39.393973 | 0.714176 | 38.570762 | 40.500488 |
| OLS | Time on Website | 0.228844 | 0.219252 | −0.061037 | 0.508471 |
| OLS | Length of Membership | 60.313531 | 1.682716 | 58.931324 | 63.202772 |
| Ridge | Avg. Session Length | 25.615790 | 0.572933 | 24.785719 | 26.259615 |
| Ridge | Time on App | 39.273496 | 0.709258 | 38.456462 | 40.371282 |
| Ridge | Time on Website | 0.230576 | 0.221892 | −0.069123 | 0.508391 |
| Ridge | Length of Membership | 60.131921 | 1.677737 | 58.750890 | 63.012028 |

Membership has the largest slope on the predictor-standardized scale. Ridge slightly shrinks the three consistently positive slopes and leaves the small website-time estimate sign-sensitive. Predictor standardization preserves the signs shown in the original-unit table. The folds share training rows, so these summaries describe sensitivity to resplitting and do not support causal or inferential conclusions about individual slopes.

## Development-only split sensitivity

The fixed protocol uses `RepeatedKFold` with five folds, ten repeats, and seed `24002`. Each of the 50 validation folds has 80 rows, and its corresponding training fold has 320. Each candidate uses the same splits and the Stage 1 hyperparameters, including forest seed `31415`. Each fold fits a fresh pipeline with any preprocessing confined to its training rows. The table reports the arithmetic mean and sample SD of fold scores. The overlapping folds make the SD descriptive.

| Model | RMSE mean ± SD | MAE mean ± SD | R² mean ± SD |
|---|---:|---:|---:|
| Mean Dummy | 77.910465 ± 5.953060 | 61.660061 ± 4.993269 | −0.009035263 ± 0.015840433 |
| Linear Regression | 10.022765 ± 0.772398 | 7.949644 ± 0.648098 | 0.982833351 ± 0.004114902 |
| Ridge | 10.024310 ± 0.771943 | 7.946762 ± 0.652281 | 0.982833675 ± 0.004083031 |
| Random Forest | 20.742794 ± 2.496378 | 15.494116 ± 1.719776 | 0.927959984 ± 0.012733613 |

The two linear pipelines differ by about 0.001546 in mean RMSE and 0.002882 in mean MAE. Their fold SDs are much larger than these differences. These development results leave the original Stage 1 model selection in place.

## Split-conformal prediction intervals

The fixed interval procedure uses OLS as its center and absolute residuals as its calibration scores. Seed `24003` shuffles the 400 development rows into 320 fitting rows and 80 calibration rows. The OLS fit uses only the 320 rows. It then predicts the 80 calibration targets and takes the `ceil((80 + 1) * (1 - 0.10)) = 73`rd smallest absolute residual. The resulting closed interval for one target is centered at the separate 320-row model's prediction with radius **13.546713584**. The fit and radius were fixed before evaluating the inherited 100-row holdout.

| Nominal coverage | Covered | Empirical coverage | Below / above | Average width |
|---|---:|---:|---:|---:|
| 90% | 83 / 100 | 83% | 9 / 8 | 27.093427168 |

The finite-sample coverage result for split conformal is marginal for a new observation under exchangeability of the calibration and new scores with the fitting procedure fixed. It does not imply coverage for a given feature value, an individual observation, or this particular set of 100 rows. These are prediction intervals for individual target values. The observed coverage was seven percentage points below nominal. The previously explored dataset, unknown sampling structure, and small calibration and evaluation sets cannot establish reliable real-world coverage. [Lei et al., *Distribution-Free Predictive Inference for Regression*](https://arxiv.org/abs/1604.04173)

## Development-only investigation of the high R²

| Predictor | Pearson with target | Spearman with target |
|---|---:|---:|
| Avg. Session Length | 0.312121 | 0.306714 |
| Time on App | 0.517695 | 0.476329 |
| Time on Website | 0.013070 | −0.006909 |
| Length of Membership | 0.800645 | 0.779246 |

Pairwise Pearson correlations among predictors have absolute values at most 0.061832. Several individually informative predictors therefore contribute to the linear fit. The OLS approximation fit on all 400 development rows, in original feature units, is

```text
Yearly Amount Spent ≈ −1058.719259224702
    + 26.063052517772 × Avg. Session Length
    + 39.095500954465 × Time on App
    +  0.237725801422 × Time on Website
    + 61.340543321807 × Length of Membership
```

In-sample OLS gave MAE **7.833049319**, RMSE **9.903796012**, and R² **0.983883120**. Pooling the 400 out-of-fold predictions from the original five development fits gave MAE **7.932677898**, RMSE **10.042119644**, and R² **0.983429776**. Pooled R² uses the mean of all 400 development observations and differs from the mean of the five fold R² values. The in-sample residual SD was **9.916199018** against target SD **78.109659967**. The count of residuals with absolute value at most `1e-8` was zero.

There were zero repeats beyond the first for complete numeric rows, predictor vectors, distinct target values, or predictor vectors rounded to two decimals. Among 79,800 development predictor pairs, zero were at Euclidean distance at most `0.10` after standardizing features on development data. The smallest distance was **0.127207824**. These checks cover exact repetition, two-decimal rounding, and one descriptive proximity threshold.

The data are compatible with a strong approximate linear relationship. The residual variation argues against an exact simple linear formula for the recorded target, while a constructed target with noise remains possible. Shared measurement or aggregation could also contribute. Establishing which explanation applies would require the original construction or collection documentation.

## Reproducibility and scope

Run from the repository root with Python 3.12.10 and the pinned dependencies. Use the authorized local input and the frozen local model. The CLI accepts `--data`, `--model`, and `--output-dir`. It writes an aggregate JSON file and leaves the Stage 1 outputs alone.

```sh
audit_dir="$(mktemp -d)"
python -m src.robustness --output-dir "$audit_dir/first"
python -m src.robustness --output-dir "$audit_dir/second"
cmp "$audit_dir/first/robustness.json" "$audit_dir/second/robustness.json"
cmp "$audit_dir/first/robustness.json" reports/stage2/robustness.json
python -m unittest discover -s tests -v
```

Two independent processes produced byte-identical JSON with SHA-256 `fea82053c7f30a6e5d55c4a21faef09ce2918fbf2ebf24d55bbf469fe9a2993e`. All 19 tests passed. The Stage 1 metrics, split manifest, diagnostic image, and local model also matched their pre-audit bytes. Numeric runtimes and libraries can affect reproducibility across platforms. The model checksum deliberately limits this audit to the exact frozen artifact.

The dataset's provenance, sampling and collection process, redistribution rights, monetary unit, and synthetic status remain unresolved. The analysis has no independent validation cohort, documented customer grouping, timestamps, or known predictor availability before the target. It supports conclusions about associations and sensitivity within this educational file. Causality, business impact, and production performance remain untested.
