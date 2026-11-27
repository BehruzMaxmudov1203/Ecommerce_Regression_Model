import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, RepeatedKFold
from threadpoolctl import threadpool_limits

from src.benchmark import FOLD_COUNT
from src.data import FEATURES
from src.evaluation import regression_metrics
from src.pipelines import candidate_pipelines
from src.robustness import (
    coefficient_estimates,
    coefficient_stability,
    conformal_radius,
    interval_summary,
    paired_bootstrap,
    repeated_cv,
    run_audit,
)


class RobustnessTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(52)
        self.X = pd.DataFrame(
            rng.normal([5, -3, 14, 0], [2, 0.5, 3, 10], size=(35, 4)),
            columns=list(FEATURES),
            index=100 + np.arange(35),
        )
        self.slopes = np.array([2.0, -3.0, 0.5, -1.25])
        self.y = self.X @ self.slopes + 7

    def test_bootstrap_matches_paired_reference(self):
        actual = np.array([1.0, 2.0, 6.0, 9.0])
        prediction = np.array([1.0, 4.0, 5.0, 5.0])
        seed, count = 91, 400
        result = paired_bootstrap(actual, prediction, seed=seed, resamples=count)
        rng = np.random.default_rng(seed)
        reference, discarded = [], 0
        while len(reference) < count:
            rows = rng.integers(len(actual), size=len(actual))
            if np.ptp(actual[rows]) == 0:
                discarded += 1
                continue
            reference.append(regression_metrics(actual[rows], prediction[rows]))
        self.assertEqual(result["valid_resamples"], count)
        self.assertEqual(result["discarded_resamples"], discarded)
        self.assertGreater(discarded, 0)
        for metric, values in result["metrics"].items():
            expected = np.quantile([row[metric] for row in reference], [0.025, 0.975])
            np.testing.assert_allclose([values["lower"], values["upper"]], expected, rtol=1e-12)
            self.assertEqual(values["estimate"], regression_metrics(actual, prediction)[metric])

    def test_bootstrap_two_rows_and_invalid_inputs(self):
        result = paired_bootstrap([1, 3], [1, 3], resamples=25, seed=7)
        self.assertGreater(result["discarded_resamples"], 0)
        self.assertEqual(result["metrics"]["r2"], {"estimate": 1.0, "lower": 1.0, "upper": 1.0})
        for actual, prediction in [([1], [1]), ([1, 1], [1, 2]), ([1, 2], [1]), ([1, np.nan], [1, 2])]:
            with self.subTest(actual=actual), self.assertRaises(ValueError):
                paired_bootstrap(actual, prediction)
        with self.assertRaises(ValueError):
            paired_bootstrap([1, 2], [1, 2], resamples=0)

    def test_coefficients_reproduce_predictions_in_original_units(self):
        train = self.X.iloc[:25]
        validation = self.X.iloc[25:]
        for name in ("LinearRegression", "Ridge"):
            with self.subTest(name=name):
                pipeline = candidate_pipelines()[name].fit(train, self.y.iloc[:25])
                slopes = coefficient_estimates(pipeline, train)
                reconstructed = validation @ slopes["original_units"] + slopes["original_intercept"]
                np.testing.assert_allclose(reconstructed, pipeline.predict(validation), atol=1e-12)
                np.testing.assert_allclose(slopes["per_predictor_sd"], slopes["original_units"] * train.std(ddof=0))
                if name == "LinearRegression":
                    np.testing.assert_allclose(slopes["original_units"], self.slopes, atol=1e-12)
                else:
                    np.testing.assert_allclose(slopes["per_predictor_sd"], pipeline.named_steps["model"].coef_)

    def test_coefficient_fold_summary_and_constant_predictor(self):
        X = self.X.copy()
        X[FEATURES[-1]] = 1.0
        y = X @ self.slopes + 7
        folds = list(KFold(n_splits=5, shuffle=True, random_state=9).split(X))
        stability, oof = coefficient_stability(X, y, folds)
        np.testing.assert_allclose(oof, y, atol=1e-12)
        for name in ("LinearRegression", "Ridge"):
            feature_summary = stability[name]["per_predictor_sd"]
            self.assertEqual(feature_summary[FEATURES[0]]["signs"]["positive"], 5)
            self.assertEqual(feature_summary[FEATURES[1]]["signs"]["negative"], 5)
            self.assertEqual(feature_summary[FEATURES[-1]]["signs"]["zero"], 5)
            values = feature_summary[FEATURES[0]]["folds"]
            self.assertAlmostEqual(feature_summary[FEATURES[0]]["sd"], np.std(values, ddof=1))
        with self.assertRaises(ValueError):
            coefficient_estimates(candidate_pipelines()["DummyRegressor"], X)

    def test_repeated_cv_uses_shared_folds_and_reports_sample_sd(self):
        repeats, seed = 2, 115
        with threadpool_limits(limits=1):
            result = repeated_cv(self.X, self.y, repeats=repeats, seed=seed)
            train, valid = next(RepeatedKFold(n_splits=FOLD_COUNT, n_repeats=repeats, random_state=seed).split(self.X))
            candidates = candidate_pipelines()
            self.assertEqual(result["scores"].keys(), candidates.keys())
            for name, pipeline in candidates.items():
                predicted = pipeline.fit(self.X.iloc[train], self.y.iloc[train]).predict(self.X.iloc[valid])
                expected = regression_metrics(self.y.iloc[valid], predicted)
                for metric, scores in result["scores"][name].items():
                    values = scores["folds"]
                    self.assertEqual(len(values), FOLD_COUNT * repeats)
                    self.assertAlmostEqual(values[0], expected[metric])
                    self.assertAlmostEqual(scores["mean"], np.mean(values))
                    self.assertAlmostEqual(scores["sd"], np.std(values, ddof=1))

    def test_repeated_cv_rejects_small_misaligned_or_constant_targets(self):
        with self.assertRaisesRegex(ValueError, "at least two observations"):
            repeated_cv(self.X.iloc[:9], self.y.iloc[:9])
        with self.assertRaisesRegex(ValueError, "matched rows"):
            repeated_cv(self.X, self.y.iloc[:-1])
        with self.assertRaisesRegex(ValueError, "constant validation target"):
            repeated_cv(self.X, self.y * 0)

    def test_conformal_uses_finite_sample_rank_and_closed_bounds(self):
        radius, rank = conformal_radius([9, 1, 2, 3], [0, 0, 0, 0], alpha=0.4)
        self.assertEqual((radius, rank), (3.0, 3))
        self.assertEqual(interval_summary([7, 13, 6, 14], [10] * 4, radius), {
            "n": 4, "covered": 2, "coverage": 0.5, "below": 1, "above": 1, "average_width": 6.0,
        })
        self.assertEqual(conformal_radius([1], [1], alpha=0.5), (0.0, 1))
        self.assertEqual(interval_summary([8], [8], 0)["coverage"], 1.0)

    def test_conformal_rejects_invalid_inputs_and_unattainable_finite_rank(self):
        with self.assertRaisesRegex(ValueError, "too small"):
            conformal_radius([1] * 8, [0] * 8)
        for alpha in (0, 1, np.nan):
            with self.subTest(alpha=alpha), self.assertRaisesRegex(ValueError, "alpha"):
                conformal_radius([1], [0], alpha=alpha)
        for radius in (-1, np.inf, np.nan):
            with self.subTest(radius=radius), self.assertRaisesRegex(ValueError, "radius"):
                interval_summary([1], [0], radius)
        with self.assertRaisesRegex(ValueError, "finite"):
            conformal_radius([np.inf], [1], alpha=0.5)

    def test_audit_does_not_overwrite_input(self):
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "robustness.json"
            destination.write_text("fixture")
            with self.assertRaisesRegex(ValueError, "separate from the input"):
                run_audit(data_path=destination, output_dir=directory)
            self.assertEqual(destination.read_text(), "fixture")
