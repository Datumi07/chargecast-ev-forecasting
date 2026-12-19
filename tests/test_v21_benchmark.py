"""Synthetic checks; no frozen dataset required."""
import unittest

import numpy as np
import pandas as pd

from src.models.v21.benchmark import metrics, prediction_table, score_on_keys
from src.models.v21.ridge import make_estimator


class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.candidates = pd.DataFrame({
            "com_id": ["001", "002", "003"],
            "reported_date": pd.to_datetime(["2026-07-01"] * 3),
            "sessions_target": [4., np.nan, 0.],
        })
        self.keys = self.candidates.iloc[[0, 2]][["com_id", "reported_date"]]

    def test_missing_targets_remain_missing_and_predictions_are_clipped(self):
        out = prediction_table(self.candidates, self.keys, [2., 1., -1.])
        self.assertTrue(pd.isna(out.loc[out.com_id == "002", "y_true"]).all())
        self.assertEqual(out.loc[out.com_id == "003", "y_pred"].item(), 0.)
        score = score_on_keys(out, self.keys.iloc[::-1])
        self.assertAlmostEqual(score["rmse"], np.sqrt(2))
        self.assertEqual(score["busy_rmse"], 2.)

    def test_missing_shared_prediction_fails(self):
        out = prediction_table(self.candidates, self.keys, [2., 1., 0.])
        with self.assertRaises(ValueError):
            score_on_keys(out.iloc[1:], self.keys)

    def test_duplicate_keys_fail(self):
        with self.assertRaises(ValueError):
            prediction_table(pd.concat([self.candidates, self.candidates]), self.keys, [0.] * 6)

    def test_ridge_scaler_fits_on_train_only(self):
        estimator = make_estimator({"alpha": 1.0})
        train = np.array([[0., 1.], [2., 3.], [4., 5.]])
        estimator.fit(train, [0., 2., 4.])
        np.testing.assert_allclose(estimator.steps[0][1].mean_, [2., 3.])
        estimator.predict([[100., 100.]])
        np.testing.assert_allclose(estimator.steps[0][1].mean_, [2., 3.])

    def test_metrics_reject_negative_predictions(self):
        with self.assertRaises(ValueError):
            metrics([1.], [-1.])


if __name__ == "__main__":
    unittest.main()
