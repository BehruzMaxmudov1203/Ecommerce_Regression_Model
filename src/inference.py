"""Validate a raw feature record and predict with a trusted saved pipeline."""

import argparse
import json
import math
from collections.abc import Mapping
from numbers import Real
from pathlib import Path

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

from .data import FEATURES, TARGET

DEFAULT_MODEL = Path("models/selected_pipeline.joblib")


def _validate_pipeline(pipeline: Pipeline) -> None:
    if not isinstance(pipeline, Pipeline):
        raise ValueError("Expected a fitted scikit-learn Pipeline")
    check_is_fitted(pipeline)
    if tuple(getattr(pipeline, "feature_names_in_", ())) != FEATURES:
        raise ValueError("Pipeline feature names or order do not match the project contract")


def load_pipeline(path: str | Path = DEFAULT_MODEL) -> Pipeline:
    """Load a pipeline from a trusted local artifact."""
    pipeline = joblib.load(path)
    _validate_pipeline(pipeline)
    return pipeline


def predict_spending(pipeline: Pipeline, record: Mapping[str, Real]) -> float:
    _validate_pipeline(pipeline)
    if not isinstance(record, Mapping) or tuple(record) != FEATURES:
        raise ValueError("Expected exactly these features in order: " + ", ".join(FEATURES))

    values = []
    for name in FEATURES:
        value = record[name]
        if isinstance(value, bool) or not isinstance(value, Real):
            raise ValueError(f"{name} must be a finite number")
        try:
            number = float(value)
        except OverflowError:
            raise ValueError(f"{name} must be a finite number") from None
        if not math.isfinite(number):
            raise ValueError(f"{name} must be a finite number")
        values.append(number)

    prediction = pipeline.predict(pd.DataFrame([values], columns=list(FEATURES)))
    if prediction.shape != (1,) or not math.isfinite(prediction[0]):
        raise ValueError("Pipeline must return one finite prediction per row")
    return float(prediction[0])


def _json_record(pairs: list[tuple]) -> dict:
    record = dict(pairs)
    if len(record) != len(pairs):
        raise ValueError("JSON feature names must be unique")
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict Yearly Amount Spent from four numbers.")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--features", required=True, help="Ordered JSON object of four numeric features")
    args = parser.parse_args()
    try:
        record = json.loads(args.features, object_pairs_hook=_json_record)
        prediction = predict_spending(load_pipeline(args.model), record)
    except (OSError, ValueError) as exc:
        parser.exit(2, f"Prediction failed: {exc}\n")
    print(json.dumps({TARGET: prediction}, allow_nan=False))


if __name__ == "__main__":
    main()
