import unittest
from datetime import date
from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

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

    def test_daily(self):
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=60).run()
        app.selectbox[0].set_value("Single day").run()
        self.assertFalse(app.exception)
        self.assertNotIn("Actual", app.dataframe[0].value)
        self.assertTrue(any("No earlier busy" in m.proto.body for m in app.get("html")))
        app.date_input[0].set_value(date(2026, 9, 28)).run()
        self.assertTrue(app.button[1].disabled)
        app.button[0].click().run()
        self.assertEqual(app.date_input[0].value, date(2026, 9, 27))
        app.button[1].click().run()
        table = app.dataframe[0].value
        self.assertEqual(len(table), 1413)
        app.radio(key="daily_mode").set_value("Evaluation").run()
        self.assertFalse(app.exception)
        result = app.dataframe[0].value
        self.assertEqual(result.Actual.sum(), 1894)
        self.assertEqual(result.Outcome.eq("False alert").sum(), int(app.metric[3].value))
        app.radio(key="daily_mode").set_value("Forecast").run()
        app.sidebar.selectbox[1].set_value(MEAN).run()
        self.assertTrue(any("+0.0%" in m.proto.body for m in app.get("html")))
        app.date_input[0].set_value(date(2026, 9, 7)).run()
        self.assertIn("No matched", app.info[0].value)
