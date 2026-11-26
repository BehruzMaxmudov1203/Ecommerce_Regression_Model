"""Validate the local CSV and expose only numeric modeling data."""

import argparse
import csv
import hashlib
import io
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

FEATURES = (
    "Avg. Session Length",
    "Time on App",
    "Time on Website",
    "Length of Membership",
)
TARGET = "Yearly Amount Spent"
EXCLUDED = ("Email", "Address", "Avatar")
NUMERIC_COLUMNS = (*FEATURES, TARGET)
RAW_COLUMNS = (*EXCLUDED, *NUMERIC_COLUMNS)
DEFAULT_DATA = Path("data/Ecommerce Customers")
MISSING_MARKERS = {"", "na", "n/a", "nan", "null", "none", "<na>"}


@dataclass(frozen=True)
class Dataset:
    numeric: pd.DataFrame
    sha256: str


def _parse_csv(content: bytes) -> tuple[pd.DataFrame, pd.DataFrame]:
    try:
        reader = csv.reader(io.StringIO(content.decode("utf-8-sig"), newline=""), strict=True)
        header = next(reader, [])
        if tuple(header) != RAW_COLUMNS:
            raise ValueError("CSV header must match the eight documented columns in order")
        rows = []
        for position, row in enumerate(reader, start=1):
            if len(row) != len(RAW_COLUMNS):
                raise ValueError(f"CSV data record {position} has an incorrect field count")
            rows.append(row)
    except (UnicodeDecodeError, csv.Error):
        raise ValueError("Input must be a well-formed UTF-8 CSV") from None

    if not rows:
        raise ValueError("CSV must have at least one data record")

    raw = pd.DataFrame(rows, columns=list(RAW_COLUMNS))
    for column in RAW_COLUMNS:
        if raw[column].str.strip().str.lower().isin(MISSING_MARKERS).any():
            raise ValueError(f"Missing values in {column}")

    numeric = raw.loc[:, list(NUMERIC_COLUMNS)].apply(
        pd.to_numeric, errors="coerce"
    ).astype("float64")
    for column in NUMERIC_COLUMNS:
        if not np.isfinite(numeric[column]).all():
            raise ValueError(f"Expected finite numeric values in {column}")
    return raw, numeric


def load_dataset(path: str | Path = DEFAULT_DATA) -> Dataset:
    content = Path(path).read_bytes()
    _, numeric = _parse_csv(content)
    return Dataset(numeric=numeric, sha256=hashlib.sha256(content).hexdigest())


def split_features_target(numeric: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    if tuple(numeric.columns) != NUMERIC_COLUMNS:
        raise ValueError("Expected the four predictors followed by the target")
    return numeric.loc[:, list(FEATURES)].copy(), numeric[TARGET].copy()


def _undefined_as_none(values: pd.DataFrame | pd.Series) -> pd.DataFrame | pd.Series:
    return values.astype(object).where(np.isfinite(values), None)


def audit_dataset(path: str | Path = DEFAULT_DATA) -> dict:
    """Calculate aggregate quality statistics without returning raw rows."""
    raw, numeric = _parse_csv(Path(path).read_bytes())
    categories = raw.loc[:, list(EXCLUDED)]
    quartiles = numeric.quantile([0.25, 0.75])
    iqr = quartiles.loc[0.75] - quartiles.loc[0.25]
    below = numeric.lt(quartiles.loc[0.25] - 1.5 * iqr).sum()
    above = numeric.gt(quartiles.loc[0.75] + 1.5 * iqr).sum()
    frequencies = categories["Avatar"].value_counts()
    target_counts, target_edges = np.histogram(numeric[TARGET], bins=10)
    return {
        "shape": list(raw.shape),
        "dtypes": pd.concat([categories, numeric], axis=1).dtypes.astype(str).to_dict(),
        "missing": raw.isna().sum().to_dict(),
        "duplicate_rows_beyond_first": int(pd.concat([categories, numeric], axis=1).duplicated().sum()),
        "duplicate_predictors_beyond_first": int(numeric[list(FEATURES)].duplicated().sum()),
        "unique_categorical_counts": categories.nunique().to_dict(),
        "avatar_singleton_labels": int(frequencies.eq(1).sum()),
        "avatar_largest_label_count": int(frequencies.max()),
        "numeric_summary": _undefined_as_none(numeric.describe()).to_dict(),
        "skewness": _undefined_as_none(numeric.skew()).to_dict(),
        "nonpositive_counts": numeric.le(0).sum().to_dict(),
        "target_histogram": {"edges": target_edges.tolist(), "counts": target_counts.tolist()},
        "iqr_flags": {
            column: {"below": int(below[column]), "above": int(above[column])}
            for column in NUMERIC_COLUMNS
        },
        "pearson_correlation": _undefined_as_none(numeric.corr()).to_dict(orient="index"),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Print aggregate CSV quality statistics.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    args = parser.parse_args()
    try:
        print(json.dumps(audit_dataset(args.data), indent=2, allow_nan=False))
    except (OSError, ValueError) as exc:
        parser.exit(2, f"Data audit failed: {exc}\n")
