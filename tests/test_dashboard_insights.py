import unittest

import pandas as pd

from src.dashboard_insights import review_notes, volume_note, alert_note, device_note, model_note, network_notes
from src.dashboard_metrics import compare


class InsightsTest(unittest.TestCase):
    def setUp(self):
        self.sample = pd.DataFrame({
            "reported_date": ["2026-09-01", "2026-09-01", "2026-09-02"],
            "com_id": [1, 2, 1], "y_true": [0, 6, 4],
            "Ridge": [3, 5, 3], "Seven-day mean": [0, 6, 4]})

    def test_concentration_and_peak_per_device(self):
        message, peak = network_notes(self.sample, "Ridge")
        self.assertIn("66.7%", message)
        self.assertIn("100.0%", message)
        self.assertIn("02 Sep", peak)
        self.assertIn("4.00 actual vs 3.00 forecast", peak)

    def test_zero_and_single_day(self):
        sample = self.sample.iloc[:1]
        message, peak = network_notes(sample, "Ridge")
        self.assertIn("No matched", message)
        self.assertNotIn("Peak", peak)
        self.assertIn("uptime is unknown", device_note(
            sample.set_index("reported_date"), "Ridge", "2026-09-01"))
        self.assertIn("No busy", alert_note(sample, "Ridge", 4))
        self.assertIn("0.000", model_note(sample, "Ridge"))

    def test_threshold_changes_alerts_only(self):
        message = alert_note(self.sample, "Ridge", 3)
        self.assertIn("1 more busy", message)
        self.assertIn("1 more false", message)
        self.assertIn("missed 1 of 2", alert_note(self.sample, "Ridge", 4))


    def test_offsetting_errors_and_cutoffs(self):
        title, text = volume_note(self.sample, "Ridge")
        self.assertIn("misleading", title)
        self.assertIn("2.00 starts below", text)
        self.assertIn("3.00 starts above", text)
        scores = compare(self.sample, ["Ridge", "Seven-day mean"])
        notes = list(review_notes(self.sample, "Ridge", scores))
        self.assertIn("100.0% of forecasts were too low", notes[1][1])
        self.assertIn("(50.0%)", notes[1][1])
        self.assertIn("add 2 alerts", notes[2][1])
        self.assertIn("No recorded", volume_note(self.sample.iloc[:1], "Ridge")[0])

    def test_repeated_misses(self):
        sample = self.sample.assign(Ridge=0, com_id=1)
        scores = compare(sample, ["Ridge", "Seven-day mean"])
        notes = list(review_notes(sample, "Ridge", scores))
        self.assertIn("2 went unflagged", notes[3][1])
