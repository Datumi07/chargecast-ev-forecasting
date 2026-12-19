"""Exercise the original audited loader end to end on synthetic device days."""
import unittest

import numpy as np
import pandas as pd

from src import model_data_v21 as loader
from src.models.v21.baselines import historical_prediction
from src.models.v21.benchmark import fit_period, prediction_table
from src.models.v21.ridge import make_estimator


class LoaderIntegrationTests(unittest.TestCase):
    def fixture(self, window):
        dates = pd.date_range("2026-06-29", "2026-07-03")
        rows = []
        for device, values in (("001", [2, 4, 3, 0, np.nan]),
                               ("002", [1, 2, 0, 5, 1])):
            for i, (day, target) in enumerate(zip(dates, values)):
                rows.append(dict(com_id=device, reported_date=day,
                    prediction_cutoff=day, label_ready_at=day+pd.Timedelta(days=1),
                    scenario="daily_feed", session_history_days=window,
                    sessions_target=target, target_valid=pd.notna(target),
                    target_conservative=np.nan if target == 0 else target,
                    forecast_candidate=True, forecast_eligible=not(device=="002" and i==4),
                    recommended_period=True, lag_7=2. if i != 2 else np.nan,
                    lag_7_missing=int(i==2), mean_sessions_7=2., valid_days_7=3))
        frame = pd.DataFrame(rows)
        manifest = dict(version="2.1", scenario="daily_feed",
                        session_history_days=window,
                        predictors=["lag_7", "lag_7_missing", "mean_sessions_7", "valid_days_7"])
        return frame, manifest

    def test_actual_loader_both_policies_and_three_models(self):
        frames = [self.fixture(w) for w in (30, 90)]
        dates = pd.date_range("2026-07-01", "2026-08-31")
        for policy, expected in (("baseline", 4), ("conservative", 2)):
            shared = loader.shared_evaluation_keys(frames, dates, target_policy=policy)
            self.assertEqual(len(shared), expected)
            for w, (frame, manifest) in zip((30, 90), frames):
                for model, factory, grid, raw in (
                    ("ridge", make_estimator, [{"alpha": 1.0}], None),
                    ("lag7", None, [{"method": "lag7"}], historical_prediction),
                    ("mean7", None, [{"method": "mean7"}], historical_prediction),
                ):
                    _, out, summary = fit_period(loader, frame, manifest, "validation",
                        model, "daily_feed", w, policy, factory, grid, shared, raw)
                    self.assertEqual(summary["matched"]["n"], expected)
                    self.assertEqual(summary["coverage"]["forecast_candidate"], 6)
                    self.assertEqual(summary["coverage"]["predictions"], 5)
                    self.assertEqual(summary["coverage"]["candidate_without_prediction"], 1)
                    self.assertEqual(summary["train_rows"], 4)
                    self.assertEqual(out.y_true.notna().sum(), expected)
                    self.assertTrue(np.isfinite(out.y_pred).all())
                    zero = out.loc[(out.com_id=="001") &
                                   (out.reported_date==pd.Timestamp("2026-07-02")), "y_true"].item()
                    if policy == "conservative":
                        self.assertTrue(pd.isna(zero))
                    else:
                        self.assertEqual(zero, 0.)

    def test_policy_mapping_never_substitutes_baseline_for_conservative(self):
        frame, manifest = self.fixture(30)
        dates = pd.date_range("2026-07-01", "2026-07-03")
        prepared = loader.prepare_origin(frame, manifest, pd.Timestamp("2026-07-01"),
                                         dates, target_policy="conservative")
        candidates = prepared["candidates"]
        self.assertNotIn("y_selected", candidates)
        self.assertEqual(list(prepared["evaluation_keys"].columns), loader.KEY)
        with self.assertRaises(ValueError):
            prediction_table(candidates.drop(columns="target_conservative"),
                             prepared["evaluation_keys"], np.ones(len(candidates)), "conservative")
        with self.assertRaises(ValueError):
            prediction_table(candidates, prepared["evaluation_keys"], np.ones(len(candidates)), "invalid")


if __name__ == "__main__":
    unittest.main()
