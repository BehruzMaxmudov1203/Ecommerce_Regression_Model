"""Fixed candidate pipelines for development-only comparison."""

from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FOREST_SEED = 31415


def candidate_pipelines() -> dict[str, Pipeline]:
    return {
        "DummyRegressor": Pipeline([
            ("model", DummyRegressor(strategy="mean")),
        ]),
        "LinearRegression": Pipeline([
            ("model", LinearRegression()),
        ]),
        "Ridge": Pipeline([
            ("scale", StandardScaler()),
            ("model", Ridge(alpha=1.0)),
        ]),
        "RandomForestRegressor": Pipeline([
            ("model", RandomForestRegressor(
                n_estimators=200, min_samples_leaf=2, random_state=FOREST_SEED, n_jobs=1
            )),
        ]),
    }
