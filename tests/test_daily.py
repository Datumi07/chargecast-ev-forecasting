import unittest
from datetime import date
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from streamlit.testing.v1 import AppTest

from src.dashboard_v21 import catalog
from src.compare_models import load_matched_forecasts
from src.dashboard_daily import MEAN, planning_inputs, priority, panel


class DailyTests(unittest.TestCase):
    def test_archive(self):
        data = load_matched_forecasts()[0].rename(columns={"mean7": MEAN})
        history = panel()
        for day in pd.to_datetime(data.reported_date).unique():
            today, prior = planning_inputs(data, day, "lightgbm_fixed")
            self.assertTrue((pd.to_datetime(prior.reported_date) < day).all())
            self.assertNotIn("y_true", today)
            dates = pd.date_range(end=day-pd.Timedelta(days=1), periods=7)
            means = history.reindex(index=dates, columns=today.index).mean()
            self.assertTrue((means-today[MEAN]).abs().lt(.000001).all())
            self.assertTrue(priority(today, MEAN).Change.eq(0).all())

    @patch("src.dashboard_v21.load_data")
    def test_daily(self, loader):
        sample = pd.DataFrame({
            "com_id": "00001",
            "reported_date": pd.date_range("2026-09-28", periods=3),
            "y_pred": [2., 4., 3.],
            "y_true": [1., 2., float("nan")],
            "matched": [True, True, False],
        })
        loader.return_value = (catalog(), {("lightgbm", 90): sample}, [], {})
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=60).run()
        app.radio(key="page").set_value("Device Explorer").run()
        self.assertFalse(app.exception)
        self.assertNotIn("Actual", app.dataframe[0].value)
        self.assertTrue(any("Monitoring Priority" in x.proto.body for x in app.get("html")))
        app.button(key="back_day").click().run()
        self.assertEqual(app.date_input(key="replay_date").value, date(2026, 9, 28))
        app.button(key="forward_day").click().run()
        self.assertEqual(app.date_input(key="replay_date").value, date(2026, 9, 29))
        app.radio(key="brief_mode").set_value("Evaluation").run()
        self.assertEqual(app.dataframe[0].value.Actual.iloc[0], 2)
        self.assertTrue(any("False alert" in x.proto.body for x in app.get("html")))
        app.button(key="forward_day").click().run()
        self.assertTrue(app.button(key="forward_day").disabled)
        self.assertTrue(any("Outcome unavailable" in x.proto.body for x in app.get("html")))
        app.date_input(key="replay_date").set_value(date(2026, 9, 1)).run()
        self.assertTrue(app.button(key="back_day").disabled)
        self.assertIn("No forecasts", app.info[0].value)
        self.assertFalse(app.exception)
