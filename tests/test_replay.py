"""Validate the published comparison and, when available, every refitted forecast."""
import os
from unittest import TestCase, skipUnless
from unittest.mock import patch
import pandas as pd
from src.compare_models import KEYS, ROOT, load_matched_forecasts


class ReplayTest(TestCase):
    def test_matched(self):
        frame, _, names = load_matched_forecasts()
        self.assertEqual(len(frame), 36483)
        self.assertEqual(int(frame.y_true.ge(4).sum()), 3281)
        self.assertFalse(frame.duplicated(KEYS).any())
        self.assertTrue(frame[names].ge(0).all().all())

    @skipUnless((ROOT / "reports/modeling/replay.csv.gz").exists(), "Run --refit first")
    def test_rebuilt_forecasts(self):
        with patch.dict(os.environ, CHARGECAST_REFIT="0"):
            published, original, _ = load_matched_forecasts()
        with patch.dict(os.environ, CHARGECAST_REFIT="1"):
            refitted, rebuilt, _ = load_matched_forecasts()
        self.assertEqual(original, rebuilt)
        pd.testing.assert_frame_equal(
            published.set_index(KEYS).sort_index(), refitted.set_index(KEYS).sort_index(),
            check_dtype=False, atol=1e-6, rtol=0,
        )
        for path in ("ridge/forecasts.csv.gz", "poisson/forecasts.csv"):
            frames = [pd.read_csv(ROOT / folder / path, dtype={"com_id": str})
                      for folder in ("reports", "reports/modeling")]
            pd.testing.assert_frame_equal(*frames, check_dtype=False, atol=1e-6, rtol=0)
        archive = pd.read_csv(ROOT / "reports/lightgbm/data/forecasts_september.csv.gz",
                              dtype={"com_id": str})
        replay = pd.read_csv(ROOT / "reports/modeling/replay.csv.gz", dtype={"com_id": str})
        primary = ((archive.model == "lightgbm_l2") & (archive.window_days == 30)
                   & (archive.training_mode == "fixed_train_feb_aug"))
        for column, mask in [("lightgbm_fixed", primary), ("lag7", archive.model == "baseline_lag7"),
                             ("mean7", archive.model == "baseline_mean7")]:
            expected = archive.loc[mask].set_index(KEYS).y_pred.dropna().sort_index()
            actual = replay.set_index(KEYS)[column].dropna().sort_index()
            pd.testing.assert_series_equal(actual, expected, check_names=False, check_dtype=False,
                                           atol=1e-6, rtol=0)
