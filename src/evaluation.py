"""Regression metrics and post-selection diagnostics."""

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import clone
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def regression_metrics(actual, predicted) -> dict:
    mae = mean_absolute_error(actual, predicted)
    mse = mean_squared_error(actual, predicted)
    return {"mae": mae, "mse": mse, "rmse": float(np.sqrt(mse)), "r2": r2_score(actual, predicted)}


def residual_summary(actual, predicted) -> dict:
    residuals = np.asarray(actual) - predicted
    absolute = np.abs(residuals)
    _, (_, _, qq_r) = stats.probplot(residuals, dist="norm")
    data = pd.DataFrame({"predicted": predicted, "residual": residuals})
    bands = pd.qcut(data["predicted"], q=4, labels=False, duplicates="drop")
    if bands.isna().all():
        bands = pd.Series(0, index=data.index)
    prediction_bands = []
    for _, group in data.groupby(bands, sort=True):
        error = group["residual"]
        prediction_bands.append({
            "n": len(error),
            "prediction_min": float(group["predicted"].min()),
            "prediction_max": float(group["predicted"].max()),
            "prediction_mean": float(group["predicted"].mean()),
            "mean_residual": float(error.mean()),
            "residual_sd": float(error.std()) if len(error) > 1 else None,
            "mae": float(error.abs().mean()),
        })

    has_variation = bool(np.ptp(residuals) > 0)
    return {
        "mean_residual": float(residuals.mean()),
        "median_residual": float(np.median(residuals)),
        "residual_sd": float(residuals.std(ddof=1)),
        "residual_min": float(residuals.min()),
        "residual_max": float(residuals.max()),
        "median_absolute_error": float(np.median(absolute)),
        "p90_absolute_error": float(np.quantile(absolute, 0.9)),
        "max_absolute_error": float(absolute.max()),
        "underpredictions": int(np.count_nonzero(residuals > 0)),
        "overpredictions": int(np.count_nonzero(residuals < 0)),
        "skewness": float(stats.skew(residuals, bias=False)) if has_variation else None,
        "excess_kurtosis": float(stats.kurtosis(residuals, bias=False)) if has_variation else None,
        # Ignore last-bit variation in this descriptive statistic across processes.
        "qq_correlation": round(float(qq_r), 12) if np.isfinite(qq_r) else None,
        "prediction_bands": prediction_bands,
    }


def ols_diagnostics(pipeline, X: pd.DataFrame, y: pd.Series) -> dict:
    """Assess variance and influence on the fitted development-only OLS candidate."""
    predictions = pipeline.predict(X)
    residuals = y.to_numpy() - predictions
    n = len(X)
    centered = X.to_numpy() - X.to_numpy().mean(axis=0)
    scales = centered.std(axis=0)
    design = np.column_stack((np.ones(n), centered / np.where(scales > 0, scales, 1.0)))
    left_vectors, _, _ = np.linalg.svd(design, full_matrices=False)
    rank = int(np.linalg.matrix_rank(design))
    leverage = (left_vectors[:, :rank] ** 2).sum(axis=1)
    leverage_threshold = 2 * rank / n
    cook_threshold = 4 / n
    result = {
        "n": n,
        "design_rank_including_intercept": rank,
        "max_leverage": float(leverage.max()),
        "leverage_threshold": leverage_threshold,
        "leverage_count_above_threshold": int((leverage > leverage_threshold).sum()),
        "cooks_distance_threshold": cook_threshold,
    }

    squared = residuals ** 2
    if rank > 1 and np.ptp(squared) > 0:
        auxiliary_r2 = LinearRegression().fit(design[:, 1:], squared).score(design[:, 1:], squared)
        statistic = n * max(auxiliary_r2, 0)
        result["koenker_breusch_pagan"] = {
            "statistic": float(statistic),
            "df": rank - 1,
            "p_value": float(stats.chi2.sf(statistic, rank - 1)),
        }

    if rank < n and squared.sum() > 0 and (leverage < 1).all():
        variance = squared.sum() / (n - rank)
        cooks = squared / (rank * variance) * leverage / (1 - leverage) ** 2
        most_influential = int(cooks.argmax())
        keep = np.arange(n) != most_influential
        sensitivity_model = clone(pipeline).fit(X.iloc[keep], y.iloc[keep])
        shifts = np.abs(predictions - sensitivity_model.predict(X))
        result.update({
            "max_cooks_distance": float(cooks.max()),
            "cooks_count_above_threshold": int((cooks > cook_threshold).sum()),
            "deletion_mean_absolute_prediction_shift": float(shifts.mean()),
            "deletion_max_absolute_prediction_shift": float(shifts.max()),
        })
    return result
