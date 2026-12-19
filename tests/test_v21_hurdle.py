"""Synthetic checks for the matched Hurdle Ridge experiment."""
import json
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from src import model_data_v21 as loader
from src.models.v21 import benchmark, hurdle


class HurdleTests(unittest.TestCase):
    def test_soft_gate_and_positive_only_fit(self):
        X = np.zeros((4, 1))
        model = hurdle.HurdleRidge().fit(X, [0, 0, 0, 3])
        np.testing.assert_allclose(model.predict(X), .75, atol=5e-4)
        self.assertEqual(model.amount_[0].n_samples_seen_, 1)
        self.assertEqual(model.gate_[0].n_samples_seen_, 4)

    def test_refit_with_single_class_and_positive_floor(self):
        X = [[0], [1], [2]]
        model = hurdle.HurdleRidge().fit(X, [0, 1, 3])
        model.fit(X, [1, 2, 3])
        np.testing.assert_allclose(model.predict([[-100], [1]]), [1, 2])
        model.fit(X, [0, 0, 0])
        np.testing.assert_array_equal(model.predict(X), [0, 0, 0])

    def test_invalid_counts(self):
        for bad in (np.nan, np.inf, -1, .5):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                hurdle.HurdleRidge().fit([[0], [1]], [0, bad])

    def test_matched_runner_excludes_delayed_labels(self):
        dates = pd.date_range("2026-05-01", "2026-09-30")
        frame = pd.DataFrame(dict(
            com_id="001", reported_date=dates, prediction_cutoff=dates,
            label_ready_at=dates + pd.offsets.MonthBegin(1) + pd.Timedelta(days=1),
            scenario="daily_feed", forecast_candidate=True, forecast_eligible=True,
            recommended_period=True, sessions_target=dates.day % 5, target_valid=True,
            weekday=dates.weekday))
        frames = {
            w: (frame.assign(session_history_days=w),
                dict(version="2.1", scenario="daily_feed", session_history_days=w,
                     predictors=["weekday"])) for w in benchmark.WINDOWS}
        shared = {p: loader.shared_evaluation_keys(list(frames.values()), pd.date_range(*bounds))
                  for p, bounds in benchmark.PERIODS.items()}
        context = (loader, frames, shared, "fixture", "synthetic")
        with tempfile.TemporaryDirectory() as tmp:
            args = Namespace(output=tmp, scenario="daily_feed", target_policy="baseline")
            with patch.object(benchmark, "arguments", return_value=args), patch.object(
                    benchmark, "load_context", return_value=context):
                hurdle.main()
            root = Path(tmp) / "hurdle_comparison"
            results = pd.read_csv(root / "comparison/daily_feed/baseline/metrics.csv")
            self.assertEqual(set(results.model), {"ridge", "hurdle"})
            self.assertEqual(len(results), 8)
            for w in benchmark.WINDOWS:
                folder = root / f"hurdle/daily_feed/baseline/{w}d"
                val = json.loads((folder / "validation_metrics.json").read_text())
                test = json.loads((folder / "test_metrics.json").read_text())
                self.assertEqual(val["matched"]["n"], 31)
                self.assertEqual(val["delayed"]["n"], 31)
                self.assertEqual(test["train_last_date"], "2026-07-31")
                self.assertEqual(test["matched"]["n"], 30)
                self.assertEqual(len(test["trials"]), 1)
                self.assertEqual(test["trials"][0]["params"], val["selected_params"])
