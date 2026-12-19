"""Selection and final fit must be invariant to truth published after September 1."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src import model_data_v21 as loader
from src.models.v21.ablation import group
from src.models.v21.alignment import methods
from src.models.v21.benchmark import KEYS, PERIODS, fit_period, prepare, sha256, split_keys, training_bounds
from src.models.v21.legacy_replay import replay
from src.models.v21.sensitivity import verified_run


def fixture():
    dates = pd.date_range("2026-02-01", "2026-09-30")
    day = np.arange(len(dates))
    frame = pd.DataFrame(dict(com_id="001", reported_date=dates, prediction_cutoff=dates,
                              label_ready_at=dates + pd.offsets.MonthEnd(0) + pd.Timedelta(days=2),
                              scenario="daily_feed", session_history_days=30,
                              sessions_target=(day % 5).astype(float), target_valid=True,
                              forecast_candidate=True, forecast_eligible=True, recommended_period=True,
                              weekday=dates.weekday, lag_1=day % 4, lag_7=day % 3, lag_7_missing=0,
                              valid_days_7=7, mean_sessions_7=1.5, zero_day_ratio_7=.2))
    manifest = dict(version="2.1", scenario="daily_feed", session_history_days=30,
                    predictors=list(frame.columns[11:]))
    return frame, manifest


class ReleaseTests(unittest.TestCase):
    def test_unpublished_truth_is_diagnostic_only(self):
        frame, manifest = fixture()
        outputs = []
        for value in (0., 500.):
            f = frame.copy()
            f.loc[f.reported_date.dt.month.eq(8), "sessions_target"] = value
            results = {}
            for period in PERIODS:
                a = prepare(loader, f, manifest, period, "baseline", None)
                for name, (factory, grid, raw) in methods().items():
                    if period == "test":
                        grid = [results[name][0]]
                    inputs = a
                    if name == "lightgbm":
                        pre = a["preprocessor"]
                        inputs = dict(a, X_train=pre.transform(a["training"], name),
                                      X_predict=pre.transform(a["candidates"], name))
                    params, out, summary = fit_period(loader, f, manifest, period, name, "daily_feed",
                        30, "baseline", factory, grid, a["evaluation_keys"], raw, inputs)
                    if period == "validation":
                        self.assertEqual(summary["matched"]["n"], 31)
                        self.assertEqual(summary["delayed"]["n"], 31)
                        results[name] = [params, out.y_pred.to_numpy(), summary["delayed"]["rmse"]]
                    else:
                        results[name].append(out.y_pred.to_numpy())
            for period, (start, end) in PERIODS.items():
                dates = pd.date_range(start, end)
                if period == "test":
                    # Rolling refits can legitimately see August from September 2.
                    dates = dates[:1]
                blocks = replay(f, dates, 90, [1, 7, 28])
                results[period] = np.stack([v.to_numpy() for v in blocks.values()])
                if period == "validation":
                    cand = f[f.reported_date.isin(dates)]
                    ready, _ = split_keys(cand[KEYS], cand, period)
                    truth = cand.set_index("reported_date").loc[ready.reported_date, "sessions_target"]
                    for scope in ("shared", "device_specific"):
                        losses = {s: ((blocks[s, scope].loc[truth.index, "001"] - truth)**2).mean()
                                  for s in (1, 7, 28)}
                        results[scope] = min(losses, key=losses.get)
            outputs.append(results)
        first, second = outputs
        for name in methods():
            self.assertEqual(first[name][0], second[name][0])
            np.testing.assert_allclose(first[name][1], second[name][1])
            self.assertNotEqual(first[name][2], second[name][2])
            np.testing.assert_allclose(first[name][3], second[name][3])
        for scope in ("shared", "device_specific"):
            self.assertEqual(first[scope], second[scope])
        for period in PERIODS:
            np.testing.assert_allclose(first[period], second[period])

    def test_ablation_removes_indicators_with_their_features(self):
        manifest = {"fixed_context": ["months_present"]}
        for name, expected in [("lag_7", "lags"), ("mean_sessions_90", "rolling90"),
                               ("months_present", "lifecycle"), ("fault_tickets_90d", "aux")]:
            self.assertEqual(group(name, manifest), expected)
            self.assertEqual(group(name + "__missing", manifest), expected)

    def test_anchor_preserves_calendar_holes(self):
        f, manifest = fixture()
        f.loc[f.reported_date.isin(pd.to_datetime(["2026-07-31", "2026-07-10"])), "forecast_eligible"] = False
        for days in (30, 90):
            start, anchor, index = training_bounds(f, "2026-09-01", "baseline", days)
            self.assertEqual(anchor, pd.Timestamp("2026-07-30"))
            self.assertEqual((anchor-start).days, days-1)
            self.assertEqual(len(index), days-1)
            a = prepare(loader, f, manifest, "test", "baseline", days)
            self.assertTrue(a["training"].index.equals(index))
            self.assertEqual(a["preprocessor"].fitted_rows, days-1)

    def test_stale_context_and_test_tuning(self):
        f, m = fixture()
        a = prepare(loader, f, m, "test", "baseline", 30)
        factory, grid, raw = methods()["ridge"]
        for period, days, trials in [("validation", 30, grid), ("test", None, grid[:1]), ("test", 30, grid)]:
            with self.assertRaisesRegex(ValueError, "context|locked"):
                fit_period(loader, f, m, period, "ridge", "daily_feed", 30, "baseline",
                           factory, trials, a["evaluation_keys"], raw, a, days)

    def test_selection_cutoff_inclusive_and_missing_release(self):
        f, _ = fixture()
        c = f.iloc[:2].copy()
        c["label_ready_at"] = pd.to_datetime(["2026-09-01", "2026-09-02"])
        ready, delayed = split_keys(c[KEYS], c, "validation")
        self.assertEqual(len(ready), 1)
        self.assertEqual(len(delayed), 1)
        for bad in (pd.NaT, pd.Timestamp("2026-09-02")):
            c.loc[c.index[0], "label_ready_at"] = bad
            with self.assertRaises(ValueError):
                split_keys(c[KEYS], c, "validation")

    def test_stale_artifact(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test_predictions.csv.gz"
            path.write_bytes(b"placeholder")
            (path.parent / "test_metrics.json").write_text(json.dumps(
                dict(run_id="a", prediction_sha256=sha256(path), training_days=30)))
            for expected, runs in [({"training_days": 90}, {}), ({}, {"30d": "b"})]:
                with self.assertRaisesRegex(ValueError, "Stale"):
                    verified_run(path, expected, runs, "30d")
            path.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "Stale"):
                verified_run(path, {}, {}, "30d")
