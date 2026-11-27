"""Audit the frozen Stage 1 benchmark and write aggregate Stage 2 results."""

import argparse
import hashlib
import json
import math
from io import BytesIO
from pathlib import Path

import joblib
import numpy as np
from scipy.spatial.distance import pdist
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import RepeatedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_is_fitted
from threadpoolctl import threadpool_limits

from .benchmark import DEFAULT_OUTPUT as STAGE1_OUTPUT
from .benchmark import FOLD_COUNT, _json_bytes, _write_artifact, compare_candidates
from .data import DEFAULT_DATA, load_dataset, split_features_target
from .evaluation import regression_metrics
from .inference import DEFAULT_MODEL, _validate_pipeline
from .pipelines import FOREST_SEED, candidate_pipelines

DEFAULT_OUTPUT = Path("reports/stage2")
STAGE1_METRICS_SHA256 = "2345c293bd3890a369a9d7930cc5ab407d2b1fbe21c1619bcbd6cd0995259bc9"
BOOTSTRAP_SEED = 24001
BOOTSTRAP_RESAMPLES = 20_000
BOOTSTRAP_LEVEL = 0.95
REPEATED_CV_SEED = 24002
CV_REPEATS = 10
CALIBRATION_SEED = 24003
CALIBRATION_FRACTION = 0.20
CONFORMAL_ALPHA = 0.10
NEAR_DUPLICATE_DISTANCE = 0.10
FORMULA_TOLERANCE = 1e-8


def _paired_vectors(actual, predicted):
    actual, predicted = np.asarray(actual, dtype=float), np.asarray(predicted, dtype=float)
    if actual.ndim != 1 or actual.shape != predicted.shape or not actual.size:
        raise ValueError("Expected nonempty, equal-length one-dimensional observation and prediction vectors")
    if not (np.isfinite(actual).all() and np.isfinite(predicted).all()):
        raise ValueError("Observations and predictions must be finite")
    return actual, predicted


def paired_bootstrap(actual, predicted, *, resamples=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED):
    """Percentile intervals from resampled observation–prediction pairs of a fixed model."""
    actual, predicted = _paired_vectors(actual, predicted)
    if actual.size < 2 or np.all(actual == actual[0]):
        raise ValueError("Bootstrap R² requires at least two distinct observed target values")
    if not isinstance(resamples, int) or isinstance(resamples, bool) or resamples < 2:
        raise ValueError("Provide at least two bootstrap resamples")

    rng = np.random.default_rng(seed)
    absolute = np.abs(actual - predicted)
    statistics = np.empty((resamples, 3))
    accepted = attempted = 0
    while accepted < resamples:
        size = min(1024, resamples - accepted)
        if attempted + size > 20 * resamples:
            raise ValueError("Unable to obtain enough nondegenerate bootstrap resamples")
        rows = rng.integers(actual.size, size=(size, actual.size))
        attempted += size
        targets = actual[rows]
        # Center relative to the first drawn value before computing each sample mean.
        shifted = targets - targets[:, :1]
        total_ss = ((shifted - shifted.mean(axis=1, keepdims=True)) ** 2).sum(axis=1)
        valid = total_ss > 0
        errors = absolute[rows[valid]]
        error_ss = (errors ** 2).sum(axis=1)
        stop = accepted + len(errors)
        statistics[accepted:stop] = np.column_stack((
            errors.mean(axis=1), np.sqrt(error_ss / actual.size), 1 - error_ss / total_ss[valid]
        ))
        accepted = stop
    if not np.isfinite(statistics).all():
        raise ValueError("Bootstrap metrics require finite arithmetic")

    point = regression_metrics(actual, predicted)
    tail = (1 - BOOTSTRAP_LEVEL) / 2
    lower, upper = np.quantile(statistics, [tail, 1 - tail], axis=0)
    return {
        "seed": seed,
        "level": BOOTSTRAP_LEVEL,
        "n": len(actual),
        "valid_resamples": accepted,
        "discarded_resamples": attempted - accepted,
        "metrics": {
            metric: {"estimate": float(point[metric]), "lower": float(lo), "upper": float(hi)}
            for metric, lo, hi in zip(("mae", "rmse", "r2"), lower, upper, strict=True)
        },
    }


def coefficient_estimates(pipeline, X_train):
    """Express fitted slopes in raw units and per training-fold predictor SD."""
    model = pipeline.named_steps.get("model")
    scaler = pipeline.named_steps.get("scale")
    if not isinstance(model, (LinearRegression, Ridge)) or (
        scaler is not None and not isinstance(scaler, StandardScaler)
    ):
        raise ValueError("Expected a linear model with optional StandardScaler")
    check_is_fitted(pipeline)
    if tuple(X_train.columns) != tuple(pipeline.feature_names_in_) or X_train.empty:
        raise ValueError("Training features must match the fitted pipeline")
    feature_sd = X_train.std(ddof=0).to_numpy()
    original = model.coef_
    if scaler is not None and scaler.with_std:
        original = original / scaler.scale_
    intercept = model.intercept_
    if scaler is not None and scaler.with_mean:
        intercept -= original @ scaler.mean_
    return {
        "original_intercept": float(intercept),
        "original_units": original,
        "per_predictor_sd": original * feature_sd,
    }


def _slope_summary(values):
    return {
        "folds": values.tolist(),
        "mean": float(values.mean()),
        "sd": float(values.std(ddof=1)),
        "min": float(values.min()),
        "max": float(values.max()),
        "signs": {
            "positive": int((values > 0).sum()),
            "negative": int((values < 0).sum()),
            "zero": int((values == 0).sum()),
        },
    }


def coefficient_stability(X, y, folds):
    """Fit both linear pipelines on the original development folds."""
    comparison = {}
    oof = np.empty(len(X))
    candidates = candidate_pipelines()
    for name in ("LinearRegression", "Ridge"):
        pipeline = candidates[name]
        fold_slopes = []
        for train, validation in folds:
            X_train = X.iloc[train]
            pipeline.fit(X_train, y.iloc[train])
            fold_slopes.append(coefficient_estimates(pipeline, X_train))
            if name == "LinearRegression":
                oof[validation] = pipeline.predict(X.iloc[validation])
        comparison[name] = {}
        for scale in ("original_units", "per_predictor_sd"):
            slopes = np.stack([fold[scale] for fold in fold_slopes])
            comparison[name][scale] = {
                feature: _slope_summary(values)
                for feature, values in zip(X.columns, slopes.T, strict=True)
            }
    return comparison, oof


def repeated_cv(X, y, *, repeats=CV_REPEATS, seed=REPEATED_CV_SEED):
    """Compare the four fixed Stage 1 candidates on shared development folds."""
    if len(X) != len(y) or len(X) < 2 * FOLD_COUNT:
        raise ValueError("Repeated CV needs matched rows and at least two observations per validation fold")
    splitter = RepeatedKFold(n_splits=FOLD_COUNT, n_repeats=repeats, random_state=seed)
    folds = list(splitter.split(X))
    targets = np.asarray(y, dtype=float)
    if targets.ndim != 1 or not np.isfinite(targets).all():
        raise ValueError("Repeated CV needs one finite target per row")
    if any(np.ptp(targets[validation]) == 0 for _, validation in folds):
        raise ValueError("Repeated CV R² is undefined for a constant validation target")
    return {
        "seed": seed, "repeats": repeats, "folds_per_repeat": FOLD_COUNT, "forest_seed": FOREST_SEED,
        "scores": compare_candidates(candidate_pipelines(), X, y, folds),
    }


def conformal_radius(actual, predicted, *, alpha=CONFORMAL_ALPHA):
    """Return the finite split-conformal radius and its one-based order-statistic rank."""
    actual, predicted = _paired_vectors(actual, predicted)
    if not 0 < alpha < 1:
        raise ValueError("Conformal alpha must be between zero and one")
    rank = math.ceil((len(actual) + 1) * (1 - alpha))
    if rank > len(actual):
        raise ValueError("Calibration sample is too small for a finite interval at this coverage")
    scores = np.abs(actual - predicted)
    if not np.isfinite(scores).all():
        raise ValueError("Calibration residuals must be finite")
    return float(np.partition(scores, rank - 1)[rank - 1]), rank


def interval_summary(actual, predicted, radius):
    actual, predicted = _paired_vectors(actual, predicted)
    if not math.isfinite(2 * radius) or radius < 0:
        raise ValueError("Prediction interval radius must be nonnegative with finite width")
    residuals = actual - predicted
    if not np.isfinite(residuals).all():
        raise ValueError("Evaluation residuals must be finite")
    below = int((residuals < -radius).sum())
    above = int((residuals > radius).sum())
    covered = len(actual) - below - above
    return {
        "n": len(actual), "covered": covered, "coverage": covered / len(actual),
        "below": below, "above": above, "average_width": 2 * radius,
    }


def _development_structure(X, y, oof):
    numeric = X.assign(**{y.name: y})
    model = candidate_pipelines()["LinearRegression"].fit(X, y)
    fit = model.predict(X)
    coefficients = coefficient_estimates(model, X)
    scales = X.std(ddof=0)
    distances = pdist((X - X.mean()) / scales.mask(scales == 0, 1.0))
    return {
        "pearson": numeric.corr(method="pearson").to_dict(),
        "target_spearman": numeric.corr(method="spearman")[y.name].drop(y.name).to_dict(),
        "linear_formula": {
            "intercept": coefficients["original_intercept"],
            "slopes": dict(zip(X.columns, coefficients["original_units"].tolist(), strict=True)),
            "in_sample": regression_metrics(y, fit),
            "pooled_out_of_fold": regression_metrics(y, oof),
            "target_sd": float(y.std(ddof=1)),
            "in_sample_residual_sd": float((y - fit).std(ddof=1)),
            "in_sample_residuals_within_tolerance": int((np.abs(y - fit) <= FORMULA_TOLERANCE).sum()),
            "formula_tolerance": FORMULA_TOLERANCE,
        },
        "duplicates": {
            "numeric_rows_beyond_first": int(numeric.duplicated().sum()),
            "predictor_vectors_beyond_first": int(X.duplicated().sum()),
            "target_values_beyond_first": int(y.duplicated().sum()),
            "rounded_predictor_vectors_beyond_first": int(X.round(2).duplicated().sum()),
            "rounding_decimals": 2,
            "near_pair_distance_threshold": NEAR_DUPLICATE_DISTANCE,
            "near_predictor_pairs": int((distances <= NEAR_DUPLICATE_DISTANCE).sum()),
            "min_pair_distance": float(distances.min()),
        },
    }


def _verified_bytes(path, expected_hash):
    content = Path(path).read_bytes()
    if hashlib.sha256(content).hexdigest() != expected_hash:
        raise ValueError(f"Stage 1 checksum mismatch for {Path(path).name}")
    return content


def run_audit(data_path=DEFAULT_DATA, model_path=DEFAULT_MODEL, output_dir=DEFAULT_OUTPUT):
    """Run the predeclared Stage 2 protocol on the exact Stage 1 inputs."""
    destination = Path(output_dir) / "robustness.json"
    if destination.resolve() in {Path(data_path).resolve(), Path(model_path).resolve()}:
        raise ValueError("Stage 2 output must use a path separate from the input data and model")
    metrics = json.loads(_verified_bytes(STAGE1_OUTPUT / "metrics.json", STAGE1_METRICS_SHA256))
    hashes = metrics["artifact_sha256"]
    manifest = json.loads(_verified_bytes(STAGE1_OUTPUT / "split_indices.json", hashes["split_indices.json"]))
    dataset = load_dataset(data_path)
    if dataset.sha256 != manifest["dataset_sha256"]:
        raise ValueError("Data checksum does not match the frozen Stage 1 split")
    frozen_model = joblib.load(BytesIO(_verified_bytes(model_path, hashes["selected_pipeline"])))
    _validate_pipeline(frozen_model)
    X, y = split_features_target(dataset.numeric)
    development, holdout = manifest["development"], manifest["holdout"]
    X_dev, y_dev = X.iloc[development], y.iloc[development]
    position = {row: offset for offset, row in enumerate(development)}
    folds = [
        ([position[row] for row in fold["train"]], [position[row] for row in fold["validation"]])
        for fold in manifest["cv_folds"]
    ]

    with threadpool_limits(limits=1):
        coefficients, oof = coefficient_stability(X_dev, y_dev, folds)
        sensitivity = repeated_cv(X_dev, y_dev)
        structure = _development_structure(X_dev, y_dev, oof)
        fit, calibration = train_test_split(
            np.arange(len(X_dev)), test_size=CALIBRATION_FRACTION, random_state=CALIBRATION_SEED
        )
        conformal_model = candidate_pipelines()["LinearRegression"].fit(X_dev.iloc[fit], y_dev.iloc[fit])
        radius, rank = conformal_radius(
            y_dev.iloc[calibration], conformal_model.predict(X_dev.iloc[calibration])
        )

        X_holdout, y_holdout = X.iloc[holdout], y.iloc[holdout]
        point_predictions = frozen_model.predict(X_holdout)
        frozen_scores = regression_metrics(y_holdout, point_predictions)
        if not all(
            math.isclose(value, metrics["holdout"]["selected"][name], rel_tol=1e-10, abs_tol=1e-12)
            for name, value in frozen_scores.items()
        ):
            raise ValueError("Saved model did not reproduce the frozen Stage 1 holdout metrics")
        uncertainty = paired_bootstrap(y_holdout, point_predictions)
        coverage = interval_summary(y_holdout, conformal_model.predict(X_holdout), radius)

    result = {
        "stage1": {
            "model": metrics["selected_model"], "dataset_sha256": dataset.sha256,
            "split_sha256": hashes["split_indices.json"], "model_sha256": hashes["selected_pipeline"],
            "metrics_sha256": STAGE1_METRICS_SHA256, "development_n": len(development),
            "holdout_n": len(holdout), "original_cv_seed": manifest["cv_seed"],
        },
        "holdout_bootstrap": uncertainty,
        "coefficient_stability": coefficients,
        "development_repeated_cv": sensitivity,
        "split_conformal": {
            "model": "LinearRegression", "alpha": CONFORMAL_ALPHA, "seed": CALIBRATION_SEED,
            "fit_n": len(fit), "calibration_n": len(calibration), "rank": rank,
            "radius": radius, "holdout": coverage,
        },
        "development_structure": structure,
    }
    _write_artifact(destination, _json_bytes(result))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    try:
        run_audit(args.data, args.model, args.output_dir)
    except (OSError, ValueError) as exc:
        parser.exit(2, f"Stage 2 audit failed: {exc}\n")
    print(args.output_dir / "robustness.json")


if __name__ == "__main__":
    main()
