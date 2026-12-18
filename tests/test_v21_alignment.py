import unittest

import numpy as np
import pandas as pd

from src.asof_history import Policy, frame_features
from src.models.v21 import lightgbm, poisson
from src.models.v21.legacy_replay import replay
from src.models.v21.sensitivity import common_predictions
from src.models.v21.diagnostics import paired_blocks


class AlignmentTests(unittest.TestCase):
    def test_paired_blocks_preserve_gap(self):
        dates = pd.date_range("2026-09-01", periods=28).repeat(2)
        losses = pd.DataFrame({"ref": 4., "new": 1.}, index=dates)
        intervals = paired_blocks(losses, "ref")
        self.assertEqual(intervals.loc["new", "lower"], -1)
        self.assertEqual(intervals.loc["new", "upper"], -1)

    def test_common_population(self):
        frame = pd.DataFrame(dict(com_id=["a", "b"], reported_date="2026-09-01",
                                  y_true=[0, 3], y_pred=[.2, 2.7]))
        subset = frame.iloc[1:]
        common = common_predictions({"primary": frame, "monthly": subset})
        self.assertEqual(common.com_id.tolist(), ["b"])
        with self.assertRaises(ValueError):
            common_predictions({"primary": frame, "monthly": subset.assign(y_true=0)})

    def test_unreleased_legacy_history(self):
        dates = pd.date_range("2026-01-01", periods=31)
        frame = pd.DataFrame(dict(com_id="01", reported_date=dates, sessions_target=3.,
                                  label_ready_at=dates[-1] + pd.Timedelta(days=1)))
        pred = replay(frame, dates[-1:], 30, [1])
        self.assertTrue(np.isnan(pred[1, "shared"].iat[0, 0]))
        frame.loc[23, "label_ready_at"] = dates[-1]
        pred = replay(frame, dates[-1:], 30, [1])
        self.assertEqual(pred[1, "shared"].iat[0, 0], 4)

    def test_loader_float_weekdays(self):
        x = pd.DataFrame({"weekday": [0., 6.]})
        out = poisson.weekday_features(x)
        np.testing.assert_array_equal(out.to_numpy(), np.eye(7)[[0, 6]])

    def test_calendar_and_leakage(self):
        dates = pd.date_range("2026-01-01", periods=92)
        g = pd.DataFrame(dict(com_id="x", reported_date=dates, target_valid=True,
                              recommended_period=True))
        values = np.full((92, 92), np.nan)
        values[:, [0, 60, 61, 84, 90, 91]] = [100, 50, 5, 3, 0, 80]

        def build(window):
            cache = values, np.isfinite(values), np.ones(92, bool), dates
            return frame_features(g, None, None, None, [], "daily_feed", window, Policy(),
                                  history_cache=cache, context_cache=pd.DataFrame())[0].iloc[-1]

        row = build(30)
        self.assertEqual(row.lag_7, 3)
        self.assertEqual(row.lag_1, 0)
        self.assertEqual(row.valid_days_7, 2)
        self.assertEqual(row.mean_sessions_7, 1.5)
        self.assertAlmostEqual(row.mean_sessions_30, 8 / 3)
        self.assertEqual(build(90).mean_sessions_90, 58 / 4)
        values[:, 91] = 900
        pd.testing.assert_series_equal(row, build(30))

    def test_offset_unknown_zero_and_unseen(self):
        rows = pd.DataFrame(dict(valid_days_7=[0, 1, 3], mean_sessions_7=[np.nan, np.nan, 2],
                                 zero_day_ratio_7=[np.nan, 1, 0], lag_1=np.nan, lag_7=np.nan,
                                 com_id=["a", "b", "c"], weekday=3, y_selected=[4, 0, 2]))
        np.testing.assert_allclose(poisson.weekly_level(rows), [1, .5, 1.75])
        pred, source = poisson.offset_prediction(rows.iloc[:1], rows, None, None,
                                                 dict(local=True, strength=1))
        np.testing.assert_allclose(pred, [2.5, .5, 1.75])
        self.assertEqual(source[1], "prior_only")

    def test_reproducible(self):
        x = pd.DataFrame(dict(weekday=np.arange(700) % 7, lag_1=np.arange(700) % 5))
        for module in (poisson, lightgbm):
            def predict():
                return module.make_estimator(module.GRID[0]).fit(x, x.lag_1).predict(x)
            np.testing.assert_allclose(predict(), predict())
