"""Guard the published aggregate summary against selection and comparison errors."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import shutil

import pandas as pd

from src.models.v21.research_summary import (
    DEFAULT_RELEASE, build, decision_table, read_release, validate_metrics,
)


class ResearchSummaryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runs, _, _, _ = read_release(DEFAULT_RELEASE)

    def test_tracked_summary_is_current(self):
        for name, rendered in build(DEFAULT_RELEASE).items():
            self.assertEqual((DEFAULT_RELEASE / "analysis" / name).read_text(encoding="utf-8"), rendered)

    def test_selection_ignores_september_scores(self):
        runs = {name: frame.copy() for name, frame in self.runs.items()}
        before = decision_table(runs).query("recommended or selected_window")
        runs["all"].loc[("test", "ridge_weekday", 30), "rmse"] = 0.001
        runs["all"].loc[("test", "lightgbm", 90), "rmse"] = 99.0
        after = decision_table(runs).query("recommended or selected_window")
        cols = ["run", "model", "window", "validation_rank", "recommended", "selected_window"]
        pd.testing.assert_frame_equal(before[cols], after[cols])

    def test_duplicate_and_missing_models_rejected(self):
        frame = self.runs["all"].reset_index()
        with self.assertRaisesRegex(ValueError, "duplicate"):
            validate_metrics(pd.concat([frame, frame.iloc[:1]]), "duplicate")
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            validate_metrics(frame.iloc[1:], "missing")

    def test_mismatched_counts_rejected(self):
        frame = self.runs["all"].reset_index()
        frame.loc[0, "n"] -= 1
        with self.assertRaisesRegex(ValueError, "Unmatched population"):
            validate_metrics(frame, "mismatched")

    def test_mixed_provenance_rejected(self):
        frame = self.runs["all"].reset_index()
        frame.loc[0, "git_commit"] = "0" * 40
        with self.assertRaisesRegex(ValueError, "Mixed provenance"):
            validate_metrics(frame, "mixed")

    def test_invalid_coverage_rejected(self):
        frame = self.runs["all"].reset_index()
        frame.loc[0, "predictions"] += 1
        with self.assertRaisesRegex(ValueError, "coverage"):
            validate_metrics(frame, "coverage")

    def test_cross_table_drift_rejected(self):
        with TemporaryDirectory() as folder:
            dest = Path(folder) / "release"
            shutil.copytree(DEFAULT_RELEASE, dest, ignore=shutil.ignore_patterns("*.png", "*.gz", "*.json"))
            path = dest / "comparison/training_history.csv"
            frame = pd.read_csv(path)
            frame.loc[frame.index[0], "rmse"] += 0.01
            frame.to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "Metric or count mismatch"):
                read_release(dest)


if __name__ == "__main__":
    unittest.main()
