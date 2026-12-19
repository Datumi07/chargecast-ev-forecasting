"""P0 contract tests; small fixtures never represent actual model scores."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.restore_v21_sources import FREEZE, REQUIRED, restore
from src.models.v21.baselines import historical_prediction
from src.models.v21.benchmark import fit_period
from src.models.v21.p0 import matched_predictions
from src.models.v21.ridge import make_estimator


class P0Tests(unittest.TestCase):
    def setUp(self):
        self.train = pd.DataFrame({
            "com_id": ["001", "001", "002"],
            "reported_date": pd.to_datetime(["2026-06-01", "2026-06-02", "2026-06-01"]),
            "label_ready_at": pd.to_datetime(["2026-06-02", "2026-06-03", "2026-06-02"]),
            "y_selected": [2., 4., 0.],
        })
        self.candidates = pd.DataFrame({
            "com_id": ["001", "002", "003", "004"],
            "reported_date": pd.to_datetime(["2026-07-01"] * 4),
            "label_ready_at": pd.to_datetime(["2026-08-02"] * 4),
            "sessions_target": [4., 0., 1., np.nan],
            "target_conservative": [4., np.nan, 1., np.nan],
            "forecast_candidate": [True] * 4,
            "forecast_eligible": [True] * 4,
            "lag_7": [5., 0., 0., 0.],
            "lag_7_missing": [0, 1, 1, 0],
            "mean_sessions_7": [2.5, np.nan, np.nan, 0.],
            "valid_days_7": [2, 0, 0, 4],
        })
        for col in ["lag_7", "lag_7_missing", "mean_sessions_7", "valid_days_7"]:
            self.train[col] = 0.
        self.manifest = {"predictors": ["lag_7", "lag_7_missing", "mean_sessions_7", "valid_days_7"]}
        self.keys = self.candidates.iloc[:3][["com_id", "reported_date"]]

    def test_baseline_preserves_zero_and_alignment(self):
        order = [3, 2, 0, 1]
        for method, expected in [("lag7", [0., 2., 5., 0.]), ("mean7", [0., 2., 2.5, 0.])]:
            pred, source = historical_prediction(self.train, self.candidates.iloc[order],
                                                  self.candidates.iloc[::-1], self.manifest,
                                                  {"method": method})
            np.testing.assert_allclose(pred, expected)
            self.assertEqual(list(source), ["direct", "global_train_mean", "direct", "device_train_mean"])

    def test_lag_missing_for_known_device_falls_back_to_training_mean(self):
        frame = self.candidates.copy()
        frame.loc[0, "lag_7_missing"] = 1
        pred, source = historical_prediction(self.train, self.candidates, frame, self.manifest, {"method": "lag7"})
        self.assertEqual(pred[0], 3.)
        self.assertEqual(source[0], "device_train_mean")

    def test_baseline_rejects_duplicate_raw_keys(self):
        with self.assertRaises(ValueError):
            historical_prediction(self.train, self.candidates, pd.concat([self.candidates, self.candidates]),
                                  self.manifest, {"method": "lag7"})

    def loader(self, train):
        candidates, keys = self.candidates, self.keys

        class Loader:
            @staticmethod
            def prepare_origin(*args, **kwargs):
                # Match the exact audited prepare_origin return contract.
                return {"training": train, "candidates": candidates, "preprocessor": None,
                        "X_train": np.array([[1.], [2.], [0.]]),
                        "X_predict": np.array([[4.], [0.], [1.], [2.]]),
                        "evaluation_keys": keys}

        return Loader()

    def test_fit_period_ridge_and_baseline_share_evaluation_keys(self):
        for model, factory, grid, raw in [
            ("ridge", make_estimator, [{"alpha": 1.0}, {"alpha": 10.0}], None),
            ("lag7", None, [{"method": "lag7"}], historical_prediction),
        ]:
            _, out, summary = fit_period(
                self.loader(self.train), self.candidates, self.manifest, "validation",
                model, "daily_feed", 30, "baseline", factory, grid, self.keys, raw)
            self.assertEqual(summary["matched"]["n"], 3)
            self.assertEqual(summary["coverage"]["predictions"], 4)
            self.assertTrue(out.loc[out.com_id.eq("004"), "y_true"].isna().all())
            self.assertTrue(np.isfinite(out.y_pred).all())
            if raw:
                self.assertAlmostEqual(summary["direct_coverage_matched"], 1 / 3)

    def test_fit_period_rejects_old_tuple_return_contract(self):
        class OldLoader:
            @staticmethod
            def prepare_origin(*args, **kwargs):
                return (None,) * 6

        with self.assertRaisesRegex(TypeError, "dictionary"):
            fit_period(OldLoader(), self.candidates, self.manifest, "validation",
                       "ridge", "daily_feed", 30, "baseline", make_estimator,
                       [{"alpha": 1.0}], self.keys)

    def test_fit_period_rejects_late_training_labels(self):
        bad = self.train.copy()
        bad.loc[0, "label_ready_at"] = pd.Timestamp("2026-07-02")
        with self.assertRaisesRegex(ValueError, "leakage"):
            fit_period(self.loader(bad), self.candidates, self.manifest, "validation",
                       "ridge", "daily_feed", 30, "baseline", make_estimator,
                       [{"alpha": 1.0}], self.keys)

    def test_restore_only_exact_missing_sources(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            repo, audit = base / "repo", base / "audit"
            hashes = {}
            for rel in REQUIRED:
                payload = rel.encode()
                path = audit / "nested" / rel
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(payload)
                hashes[rel] = hashlib.sha256(payload).hexdigest()
            manifest = repo / FREEZE
            manifest.parent.mkdir(parents=True)
            manifest.write_text(json.dumps({"status": "READY_FOR_CONTROLLED_BENCHMARK", "source_files": hashes}))
            self.assertEqual(restore(repo, [audit], apply=False), 1)
            self.assertEqual(restore(repo, [audit], apply=True), 0)
            mismatch = repo / sorted(REQUIRED)[0]
            mismatch.write_bytes(b"preserve existing changes")
            self.assertEqual(restore(repo, [audit], apply=True), 1)
            self.assertEqual(mismatch.read_bytes(), b"preserve existing changes")

    def test_matched_predictions_preserves_device_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "pred.csv.gz"
            self.candidates.assign(matched=[True, True, False, False]).to_csv(path, index=False)
            out = matched_predictions(path)
            self.assertEqual(out.com_id.tolist(), ["001", "002"])


if __name__ == "__main__":
    unittest.main()
