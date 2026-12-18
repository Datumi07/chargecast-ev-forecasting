"""Exercise the model independently of the frozen loader."""
import unittest

import numpy as np
import pandas as pd

from src.models.v21.lightgbm import GRID, make_estimator


class LightGBMTest(unittest.TestCase):
    def test_native_missing_and_signal(self):
        x = np.tile([0., 1., np.nan, 3.], 150)
        X = pd.DataFrame({"lag": x, "lag_missing": np.isnan(x).astype(int)})
        y = np.tile([0., 2., 1., 6.], 150)
        for params in GRID:
            with self.subTest(params=params):
                model = make_estimator(params)
                self.assertEqual(model.random_state, 42)
                self.assertEqual(model.objective, "regression")
                model.fit(X.iloc[:480], y[:480])
                pred = model.predict(X.iloc[480:])
                self.assertTrue(np.isfinite(pred).all())
                np.testing.assert_allclose(pred, y[480:], atol=0.01)

    def test_shared_runner_on_synthetic_periods(self):
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from types import SimpleNamespace
        from unittest.mock import Mock

        from src.models.v21.benchmark import run, PERIODS

        train = pd.DataFrame({
            "com_id": [str(i) for i in range(400)],
            "reported_date": pd.Timestamp("2026-03-01"),
            "label_ready_at": pd.Timestamp("2026-04-02"),
            "y_selected": np.tile([0., 5.], 200),
        })
        frame = pd.DataFrame({
            "com_id": ["001", "002", "003"] * 2,
            "reported_date": pd.to_datetime(np.repeat([v[0] for v in PERIODS.values()], 3)),
            "forecast_candidate": True, "forecast_eligible": [True, True, True] * 2,
            "label_ready_at": pd.to_datetime(["2026-08-02"] * 3 + ["2026-10-02"] * 3),
            "sessions_target": [0., 5., np.nan] * 2,
        })
        loader = Mock()
        shared = {}
        batches = {}
        for period, (origin, _) in PERIODS.items():
            candidates = frame.loc[frame.reported_date.eq(origin)]
            keys = candidates.iloc[:2][["com_id", "reported_date"]]
            shared[period] = keys
            batches[pd.Timestamp(origin)] = dict(
                training=train, candidates=candidates, preprocessor=None, X_train=pd.DataFrame({"lag": np.tile([0., 1.], 200)}),
                X_predict=pd.DataFrame({"lag": [0., 1., np.nan]}, index=candidates.index), evaluation_keys=keys)
        loader.prepare_origin.side_effect = lambda *a, **kw: batches[kw["fit_origin"]]
        frames = {w: (frame, {"predictors": ["lag"]}) for w in (30, 90)}
        with TemporaryDirectory() as folder:
            args = SimpleNamespace(output=folder, scenario="daily_feed", target_policy="baseline")
            run("lightgbm", make_estimator, GRID, args,
                context=(loader, frames, shared, "synthetic", "synthetic"))
            for window in ("30d", "90d"):
                root = Path(folder) / "lightgbm/daily_feed/baseline" / window
                val = json.loads((root / "validation_metrics.json").read_text())
                test = json.loads((root / "test_metrics.json").read_text())
                best = min(val["trials"], key=lambda row: row["rmse"])
                self.assertEqual(len(val["trials"]), len(GRID))
                self.assertEqual([t["params"] for t in test["trials"]], [best["params"]])
                pred = pd.read_csv(root / "test_predictions.csv.gz")
                self.assertEqual(pred.y_true.isna().sum(), 1)
                self.assertEqual(pred.matched.sum(), 2)
                self.assertTrue((pred.y_pred >= 0).all())
