import unittest
from datetime import date
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from streamlit.testing.v1 import AppTest

from src.dashboard_v21 import NAMES, catalog
from src.device_brief import count_text, evaluation_notes

APP = str(Path(__file__).resolve().parents[1] / "app.py")


def html(app):
    return " ".join(node.proto.body for node in app.get("html"))


class ExplorerTest(unittest.TestCase):
    def setUp(self):
        # Small in-memory test fixture. CI does not ship row-level predictions.
        sample = pd.DataFrame({
            "com_id": [f"{i:05d}" for i in range(11)],
            "reported_date": pd.Timestamp("2026-09-29"),
            "y_pred": [3.999937298] + list(range(10)),
            "y_true": [5] + list(range(10)),
            "matched": True,
        })
        self.runs = {(model, w): sample.copy() for model in NAMES for w in (30, 90)}
        loader = patch("src.dashboard_v21.load_data", return_value=(catalog(), self.runs, [], {}))
        loader.start()
        self.addCleanup(loader.stop)
        self.app = AppTest.from_file(APP, default_timeout=60)

    def test_aggregate_only(self):
        self.runs.clear()
        app = self.app.run()
        self.assertFalse(app.exception)
        self.assertEqual(app.selectbox(key="method").value, "lightgbm")
        self.assertEqual(app.radio(key="lookback").value, 90)
        for text in ("39,512", "1.1421", "0.7819", "+8.14%"):
            self.assertIn(text, html(app))
        app.radio(key="page").set_value("Model Comparison").run()
        scores = app.dataframe[0].value
        self.assertEqual(len(scores), 12)
        self.assertTrue(scores.RMSE.is_monotonic_increasing)
        self.assertEqual(scores.iloc[0].Method, "LightGBM")
        app.radio(key="page").set_value("Device Explorer").run()
        self.assertFalse(app.exception)
        self.assertIn("local V2.1 predictions", app.info[0].value)

    def test_replay(self):
        app = self.app.run()
        app.radio(key="page").set_value("Device Explorer").run()
        app.selectbox(key="method").set_value("ridge").run()
        next(x for x in app.selectbox if x.label == "Device ID").set_value("00000").run()
        self.assertFalse(app.exception)
        self.assertIn("Monitoring Priority", html(app))
        self.assertIn("Below threshold", html(app))
        self.assertNotIn("Actual", app.dataframe[0].value)
        app.radio(key="brief_mode").set_value("Evaluation").run()
        self.assertFalse(app.exception)
        scores = app.dataframe[0].value.set_index("Method")
        self.assertEqual(len(scores), 6)
        self.assertLess(scores.loc["Ridge", "Forecast"], 4)
        self.assertIn("3.9999373", html(app))
        self.assertIn("Missed busy day", html(app))
        self.assertAlmostEqual(scores.loc["Ridge", "Error"], 3.999937298 - 5, places=3)

    def test_network(self):
        app = self.app.run()
        app.radio(key="page").set_value("Network Insights").run()
        top = app.dataframe[0].value
        self.assertEqual(len(top), 10)
        self.assertTrue(top.y_pred.is_monotonic_decreasing)
        self.assertLess(top.loc[top.com_id == "00000", "y_pred"].item(), 4)
        app.radio(key="brief_mode").set_value("Evaluation").run()
        day = date(2026, 9, 29)
        limits = next(x for x in app.date_input if x.label == "Network analysis range")
        limits.set_value((day, day)).run()
        self.assertFalse(app.exception)
        daily = app.dataframe[0].value
        self.assertEqual(len(daily), 1)
        self.assertEqual(daily.iloc[0].Devices, 11)
        self.assertEqual(daily.iloc[0].Actual, 50)

    def test_busy_threshold(self):
        for pred in (3.998213627232766, 3.999937298, 4.0, 4.0001):
            with self.subTest(pred=pred):
                notes = evaluation_notes("lightgbm", pred, 6, True, 4.1)
                self.assertIn(count_text(pred), notes[0][1])
                self.assertEqual(float(count_text(pred)) >= 4, pred >= 4)
                self.assertEqual(notes[1][0], "Missed busy day" if pred < 4 else "Busy day detected")
