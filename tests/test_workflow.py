import csv
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np
from sklearn.model_selection import cross_validate

from src.benchmark import CV_SEED, FOLD_COUNT, SPLIT_SEED, make_splits, run_benchmark
from src.data import FEATURES, NUMERIC_COLUMNS, RAW_COLUMNS, TARGET, audit_dataset, load_dataset
from src.data import split_features_target
from src.inference import load_pipeline, predict_spending
from src.pipelines import FOREST_SEED, candidate_pipelines


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.csv_path = self.root / "fixture.csv"
        rng = np.random.default_rng(7)
        predictors = rng.normal([33, 12, 37, 3.5], 1, size=(55, 4))
        target = predictors @ np.array([25, 38, 0.5, 62]) - 1040
        self.records = [
            [f"fixture-identifier-{i}", f"fixture-location-{i}", "blue", *features, outcome]
            for i, (features, outcome) in enumerate(zip(predictors, target, strict=True))
        ]
        self.write_csv()

    def write_csv(self, header=RAW_COLUMNS, records=None):
        with self.csv_path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(header)
            writer.writerows(self.records if records is None else records)

    def test_data_schema_and_target_separation(self):
        dataset = load_dataset(self.csv_path)
        X, y = split_features_target(dataset.numeric)
        self.assertEqual(tuple(X.columns), FEATURES)
        self.assertEqual(y.name, TARGET)
        self.assertEqual(X.shape, (55, 4))
        self.assertEqual(y.shape, (55,))
        self.assertEqual(tuple(dataset.numeric.columns), NUMERIC_COLUMNS)
        self.assertEqual(dataset.sha256, hashlib.sha256(self.csv_path.read_bytes()).hexdigest())
        with self.assertRaises(ValueError):
            split_features_target(dataset.numeric.loc[:, list(reversed(NUMERIC_COLUMNS))])

    def test_wrong_headers_and_record_width_are_rejected(self):
        for header in (
            RAW_COLUMNS[:-1],
            (*RAW_COLUMNS[:-1], RAW_COLUMNS[-2]),
            tuple(reversed(RAW_COLUMNS)),
            (*RAW_COLUMNS, "Extra"),
        ):
            with self.subTest(header=header):
                self.write_csv(header)
                with self.assertRaisesRegex(ValueError, "header"):
                    load_dataset(self.csv_path)
        self.write_csv(records=[self.records[0][:-1]])
        with self.assertRaisesRegex(ValueError, "field count"):
            load_dataset(self.csv_path)

    def test_missing_and_invalid_values_are_rejected_without_echoing_input(self):
        for column, value, error in (
            (0, "", "Missing values"),
            (2, "   ", "Missing values"),
            (3, "NaN", "Missing values"),
            (4, "fixture-private-string", "finite numeric values"),
            (5, "inf", "finite numeric values"),
            (7, "-Infinity", "finite numeric values"),
        ):
            with self.subTest(column=column, value=value):
                record = self.records[0].copy()
                record[column] = value
                self.write_csv(records=[record])
                with self.assertRaisesRegex(ValueError, error) as caught:
                    load_dataset(self.csv_path)
                self.assertNotIn("fixture-", str(caught.exception))

    def test_audit_uses_aggregates_and_benchmark_rejects_repeated_predictors(self):
        same_predictors = ["new-id", "new-location", "blue", *self.records[0][3:]]
        self.write_csv(records=[*self.records, self.records[0], same_predictors])
        audit = audit_dataset(self.csv_path)
        self.assertEqual(audit["duplicate_rows_beyond_first"], 1)
        self.assertEqual(audit["duplicate_predictors_beyond_first"], 2)
        self.assertNotIn("fixture-", json.dumps(audit))
        with self.assertRaisesRegex(ValueError, "group-aware"):
            run_benchmark(self.csv_path, self.root / "out", self.root / "model.joblib")

    def test_audit_serializes_undefined_statistics_as_null(self):
        self.write_csv(records=self.records[:1])
        audit = audit_dataset(self.csv_path)
        self.assertIsNone(audit["numeric_summary"][TARGET]["std"])
        self.assertIsNone(audit["pearson_correlation"][TARGET][FEATURES[0]])
        json.dumps(audit, allow_nan=False)

    def test_reproducible_splits_and_fold_local_preprocessing(self):
        X, y = split_features_target(load_dataset(self.csv_path).numeric)
        development, holdout, folds = make_splits(len(X))
        repeat_dev, repeat_holdout, repeat_folds = make_splits(len(X))
        np.testing.assert_array_equal(development, repeat_dev)
        np.testing.assert_array_equal(holdout, repeat_holdout)
        self.assertSetEqual(set(development) & set(holdout), set())
        self.assertSetEqual(set(development) | set(holdout), set(range(len(X))))
        self.assertEqual(len(folds), FOLD_COUNT)

        X_dev, y_dev = X.iloc[development], y.iloc[development]
        ridge = candidate_pipelines()["Ridge"]
        result = cross_validate(ridge, X_dev, y_dev, cv=folds, return_estimator=True)
        validation_rows = []
        for (train, validation), (train2, validation2), fitted in zip(
            folds, repeat_folds, result["estimator"], strict=True
        ):
            np.testing.assert_array_equal(train, train2)
            np.testing.assert_array_equal(validation, validation2)
            self.assertSetEqual(set(train) & set(validation), set())
            np.testing.assert_allclose(fitted.named_steps["scale"].mean_, X_dev.iloc[train].mean())
            validation_rows.extend(development[validation])
        self.assertCountEqual(validation_rows, development)

    def test_every_pipeline_trains_and_returns_finite_predictions(self):
        X, y = split_features_target(load_dataset(self.csv_path).numeric)
        for name, model in candidate_pipelines().items():
            with self.subTest(model=name):
                preds = model.fit(X.iloc[:40], y.iloc[:40]).predict(X.iloc[40:])
                self.assertEqual(preds.shape, (15,))
                self.assertTrue(np.isfinite(preds).all())

    def test_saved_pipeline_and_validated_inference(self):
        X, y = split_features_target(load_dataset(self.csv_path).numeric)
        record = X.iloc[0].to_dict()
        model_file = self.root / "model.joblib"
        pipeline = candidate_pipelines()["LinearRegression"].fit(X, y)
        joblib.dump(pipeline, model_file)
        reloaded = load_pipeline(model_file)
        output = predict_spending(reloaded, record)
        self.assertIsInstance(output, float)
        self.assertAlmostEqual(output, pipeline.predict(X.iloc[[0]])[0], places=12)
        self.assertTrue(np.isfinite(output))

        for invalid in (
            dict(reversed(list(record.items()))),
            dict(list(record.items())[1:]),
            {**record, TARGET: 5},
            {**record, FEATURES[0]: "33"},
            {**record, FEATURES[0]: None},
            {**record, FEATURES[0]: True},
            {**record, FEATURES[0]: np.nan},
            {**record, FEATURES[0]: np.inf},
            {**record, FEATURES[0]: -np.inf},
            {**record, FEATURES[0]: 10 ** 500},
        ):
            with self.subTest(invalid_type=type(invalid.get(FEATURES[0]))):
                with self.assertRaises(ValueError):
                    predict_spending(reloaded, invalid)

    def test_saved_pipeline_with_wrong_contract_is_rejected(self):
        X, y = split_features_target(load_dataset(self.csv_path).numeric)
        wrong = candidate_pipelines()["LinearRegression"].fit(X[X.columns[::-1]], y)
        model_file = self.root / "model.joblib"
        joblib.dump(wrong, model_file)
        with self.assertRaisesRegex(ValueError, "order"):
            load_pipeline(model_file)
        joblib.dump(candidate_pipelines()["LinearRegression"], model_file)
        with self.assertRaisesRegex(ValueError, "not fitted"):
            load_pipeline(model_file)

    def test_benchmark_selection_artifacts_and_model_are_reproducible(self):
        X, y = split_features_target(load_dataset(self.csv_path).numeric)
        first, second = self.root / "first", self.root / "second"
        first_model, second_model = first / "model.joblib", second / "model.joblib"
        metrics = run_benchmark(self.csv_path, first, first_model)
        repeated = run_benchmark(self.csv_path, second, second_model)
        for filename in ("metrics.json", "split_indices.json", "diagnostics.png", "model.joblib"):
            self.assertEqual((first / filename).read_bytes(), (second / filename).read_bytes())
        self.assertEqual(metrics, repeated)
        winner = min(metrics["cv"], key=lambda name: metrics["cv"][name]["rmse"]["mean"])
        self.assertEqual(metrics["selected_model"], winner)

        splits = json.loads((first / "split_indices.json").read_bytes())
        self.assertEqual((splits["split_seed"], splits["cv_seed"], splits["forest_seed"]),
                         (SPLIT_SEED, CV_SEED, FOREST_SEED))
        self.assertEqual(len(splits["cv_folds"]), FOLD_COUNT)
        fitted = candidate_pipelines()[winner].fit(X.iloc[splits["development"]], y.iloc[splits["development"]])
        holdout = X.iloc[splits["holdout"]]
        model = load_pipeline(first_model)
        np.testing.assert_allclose(model.predict(holdout), fitted.predict(holdout))
        self.assertAlmostEqual(
            predict_spending(model, holdout.iloc[0].to_dict()), model.predict(holdout.iloc[[0]])[0]
        )


if __name__ == "__main__":
    unittest.main()
