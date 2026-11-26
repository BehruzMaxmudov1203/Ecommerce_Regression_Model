"""Compare fixed candidates on development folds, then score one holdout."""

import argparse
import hashlib
import json
import platform
from importlib.metadata import version
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile

import joblib
import numpy as np
from sklearn.model_selection import KFold, cross_validate, train_test_split
from threadpoolctl import threadpool_limits

from .data import DEFAULT_DATA, FEATURES, TARGET, load_dataset, split_features_target
from .evaluation import ols_diagnostics, regression_metrics, residual_summary
from .figures import diagnostics_png
from .inference import DEFAULT_MODEL
from .pipelines import FOREST_SEED, candidate_pipelines

DEFAULT_OUTPUT = Path("reports/benchmark")
SPLIT_SEED = 2026
CV_SEED = 1729
HOLDOUT_FRACTION = 0.20
FOLD_COUNT = 5
SELECTION_METRIC = "rmse"
SCORERS = {
    "rmse": "neg_root_mean_squared_error",
    "mae": "neg_mean_absolute_error",
    "r2": "r2",
}


def make_splits(n_rows: int) -> tuple[np.ndarray, np.ndarray, list]:
    development, holdout = train_test_split(
        np.arange(n_rows), test_size=HOLDOUT_FRACTION, random_state=SPLIT_SEED, shuffle=True
    )
    if len(development) < 2 * FOLD_COUNT or len(holdout) < 2:
        raise ValueError("Benchmark needs at least two observations per validation fold and holdout")
    folds = list(KFold(n_splits=FOLD_COUNT, shuffle=True, random_state=CV_SEED).split(development))
    return development, holdout, folds


def split_manifest(data_hash, development, holdout, folds) -> dict:
    return {
        "dataset_sha256": data_hash,
        "index_convention": "Zero-based CSV data record positions, excluding the header",
        "holdout_fraction": HOLDOUT_FRACTION,
        "split_seed": SPLIT_SEED,
        "cv_seed": CV_SEED,
        "forest_seed": FOREST_SEED,
        "development": development.tolist(),
        "holdout": holdout.tolist(),
        "cv_folds": [
            {"train": development[train].tolist(), "validation": development[validation].tolist()}
            for train, validation in folds
        ],
    }


def compare_candidates(candidates, X, y, folds) -> dict:
    comparison = {}
    for name, pipeline in candidates.items():
        scores = cross_validate(
            pipeline, X, y, scoring=SCORERS, cv=folds, n_jobs=1, error_score="raise"
        )
        comparison[name] = {}
        for metric in SCORERS:
            values = scores[f"test_{metric}"]
            if metric in ("rmse", "mae"):
                values = -values
            comparison[name][metric] = {
                "folds": values.tolist(),
                "mean": float(values.mean()),
                "sd": float(values.std(ddof=1)),
            }
    return comparison


def _json_bytes(content: dict) -> bytes:
    return (json.dumps(content, indent=2, allow_nan=False) + "\n").encode("utf-8")


def _write_artifact(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
        staged = Path(temporary.name)
        try:
            temporary.write(content)
            temporary.close()
            staged.replace(path)
        finally:
            staged.unlink(missing_ok=True)


def run_benchmark(
    data_path: str | Path = DEFAULT_DATA,
    output_dir: str | Path = DEFAULT_OUTPUT,
    model_path: str | Path = DEFAULT_MODEL,
) -> dict:
    output_dir, model_path = Path(output_dir), Path(model_path)
    paths = {
        "split_indices.json": output_dir / "split_indices.json",
        "diagnostics.png": output_dir / "diagnostics.png",
        "metrics.json": output_dir / "metrics.json",
        "selected_pipeline": model_path,
    }
    reserved = {Path(data_path).resolve(), DEFAULT_DATA.resolve()}
    destinations = {path.resolve() for path in paths.values()}
    if len(destinations) != len(paths) or destinations & reserved:
        raise ValueError("Benchmark outputs must use distinct paths outside the raw input files")

    dataset = load_dataset(data_path)
    X, y = split_features_target(dataset.numeric)
    if X.duplicated().any():
        raise ValueError("Repeated predictor vectors require a group-aware split protocol")
    development, holdout, folds = make_splits(len(X))
    X_dev, y_dev = X.iloc[development], y.iloc[development]
    candidates = candidate_pipelines()

    with threadpool_limits(limits=1):
        comparison = compare_candidates(candidates, X_dev, y_dev, folds)
        selected = min(comparison, key=lambda name: comparison[name][SELECTION_METRIC]["mean"])
        model = candidates[selected].fit(X_dev, y_dev)

        X_holdout, y_holdout = X.iloc[holdout], y.iloc[holdout]
        predicted = model.predict(X_holdout)
        selected_metrics = regression_metrics(y_holdout, predicted)
        if selected == "DummyRegressor":
            baseline_metrics = selected_metrics
        else:
            baseline = candidates["DummyRegressor"].fit(X_dev, y_dev)
            baseline_metrics = regression_metrics(y_holdout, baseline.predict(X_holdout))

        ols = model if selected == "LinearRegression" else candidates["LinearRegression"].fit(X_dev, y_dev)
        development_diagnostics = ols_diagnostics(ols, X_dev, y_dev)
        holdout_residuals = residual_summary(y_holdout, predicted)

    buffer = BytesIO()
    joblib.dump(model, buffer)
    artifacts = {
        "split_indices.json": _json_bytes(split_manifest(dataset.sha256, development, holdout, folds)),
        "diagnostics.png": diagnostics_png(y_holdout, predicted, holdout_residuals["prediction_bands"]),
        "selected_pipeline": buffer.getvalue(),
    }
    metrics = {
        "dataset_sha256": dataset.sha256,
        "features": list(FEATURES),
        "target": TARGET,
        "development_count": len(development),
        "holdout_count": len(holdout),
        "selection_metric": f"Mean development CV {SELECTION_METRIC.upper()} (lower is better)",
        "selected_model": selected,
        "cv": comparison,
        "holdout": {"selected": selected_metrics, "dummy_mean": baseline_metrics},
        "holdout_residuals": holdout_residuals,
        "development_ols_diagnostics": development_diagnostics,
        "environment": {
            "python": platform.python_version(),
            "system": platform.system(),
            "machine": platform.machine(),
            "libraries": {
                name: version(name) for name in
                ("joblib", "matplotlib", "numpy", "pandas", "scikit-learn", "scipy", "threadpoolctl")
            },
        },
        "artifact_sha256": {
            name: hashlib.sha256(content).hexdigest() for name, content in artifacts.items()
        },
    }
    artifacts["metrics.json"] = _json_bytes(metrics)
    for name, content in artifacts.items():
        _write_artifact(paths[name], content)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    args = parser.parse_args()
    try:
        metrics = run_benchmark(args.data, args.output_dir, args.model)
    except (OSError, ValueError) as exc:
        parser.exit(2, f"Benchmark failed: {exc}\n")
    print(json.dumps({"selected_model": metrics["selected_model"], "holdout": metrics["holdout"]}, indent=2))


if __name__ == "__main__":
    main()
