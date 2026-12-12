import unittest
from datetime import date
from pathlib import Path
from streamlit.testing.v1 import AppTest


class ExplorerTest(unittest.TestCase):
    def test_replay(self):
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"))
        app.run(timeout=60)
        self.assertFalse(app.exception)
        app.selectbox[0].select_index(1).run(timeout=60)
        app.selectbox[1].select_index(0)
        app.radio[0].set_value("Ridge").run(timeout=60)
        self.assertFalse(app.exception)
        self.assertIn("Ridge", app.metric[0].label)
        scores = app.dataframe[0].value
        self.assertEqual(len(scores), 5)
        self.assertTrue(scores["Absolute error"].is_monotonic_increasing)
        self.assertAlmostEqual(scores.loc["Ridge", "Forecast"], float(app.metric[0].value), places=2)
        self.assertTrue(scores["Period MAE"].ge(0).all())
        self.assertAlmostEqual(float(app.metric[0].value) - float(app.metric[1].value),
                               float(app.metric[2].value), places=2)

    def test_network(self):
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"))
        app.run(timeout=60)
        app.segmented_control[0].set_value("Network").run(timeout=60)
        self.assertFalse(app.exception)
        self.assertEqual(app.metric[1].value, "36,483")
        scores = app.dataframe[0].value
        self.assertEqual(scores.index[0], "LightGBM")
        self.assertAlmostEqual(scores.iloc[0]["RMSE"], 1.1304, places=4)
        day = date(2026, 9, 2)
        app.date_input[0].set_value((day, day)).run(timeout=60)
        self.assertFalse(app.exception)
        self.assertEqual(app.metric[0].value, app.metric[1].value)
        self.assertEqual(len(app.dataframe[1].value), 10)
