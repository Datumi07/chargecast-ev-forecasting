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

    def test_validation_export(self):
        app = self.app.run()
        app.radio(key="page").set_value("Model Comparison").run()
        with patch("streamlit.download_button") as button:
            next(x for x in app.radio if x.label == "Score period").set_value("validation").run()
        from io import StringIO
        data = pd.read_csv(StringIO(button.call_args.args[1]))
        self.assertEqual(button.call_args.args[2], "validation-methods.csv")
        self.assertEqual(len(data), 12)
        self.assertTrue(data["Device-days"].eq(42370).all())
        self.assertEqual(set(data.Source), {"Released", "Supplemental"})
        self.assertTrue(data.loc[data.Source.eq("Supplemental"), "Bias"].isna().all())

    def test_network_export_range_and_no_busy_days(self):
        for frame in self.runs.values():
            frame["y_true"] = 1
            frame.loc[0, "reported_date"] = pd.Timestamp("2026-09-28")
        app = self.app.run()
        app.radio(key="page").set_value("Network Insights").run()
        app.radio(key="brief_mode").set_value("Evaluation").run()
        day = date(2026, 9, 28)
        with patch("streamlit.download_button") as button:
            next(x for x in app.date_input if x.label == "Network analysis range").set_value((day, day)).run()
        self.assertFalse(app.exception)
        self.assertIn("0.0%", html(app))
        csv = button.call_args.args[1]
        self.assertIn("2026-09-28", csv)
        self.assertNotIn("2026-09-29", csv)


class ArchiveTest(unittest.TestCase):
    def test_alignment(self):
        from src.dashboard_v21 import align, merge_truth
        keys = pd.MultiIndex.from_product([["001"], pd.date_range("2026-09-01", periods=3)])
        values = pd.Series([2., 3., float("nan")], index=keys)
        with self.assertRaises(ValueError):
            align(values.iloc[:1], values.iloc[1:2])
        known = merge_truth(None, values)
        known = merge_truth(known, pd.Series([4.], index=keys[2:]))
        self.assertEqual(len(known), 3)
        with self.assertRaisesRegex(ValueError, "Conflicting actual"):
            merge_truth(known, pd.Series([7.], index=keys[1:2]))

    def test_loader_excludes_conflicting_unmatched_actual(self):
        import hashlib
        import json
        from tempfile import TemporaryDirectory
        from src.dashboard_v21 import folder, load_data, measures, signature
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = []
            for model, actual in [("lightgbm", 2), ("ridge", 7), ("mean7", 2)]:
                params = dict(scenario="daily_feed", target_policy="baseline", window=90)
                df = pd.DataFrame(dict(com_id="001", reported_date=["2026-09-01", "2026-09-02"],
                    matched=[True, False], y_pred=[4., 3.], y_true=[5., actual],
                    fit_origin="2026-09-01", model=model, **params))
                path = folder(root, model, 90)
                path.mkdir(parents=True)
                file = path / "test_predictions.csv.gz"
                df.to_csv(file, index=False)
                meta = dict(**params, run_id="run", git_commit="commit", source_sha256="source",
                            freeze_sha256="freeze", prediction_sha256=hashlib.sha256(file.read_bytes()).hexdigest())
                (path / "test_metrics.json").write_text(json.dumps(meta))
                rows.append(dict(**params, model=model, Method=NAMES[model], devices=1, period="test",
                                 predictions=2, scored_eligible=2, source="Released", freeze_sha256="freeze",
                                 **measures(df[df.matched])))
            with patch("src.dashboard_v21.catalog", return_value=pd.DataFrame(rows)):
                _, runs, errors, _ = load_data(root, signature(root))
            self.assertEqual(set(runs), {("lightgbm", 90), ("mean7", 90)})
            self.assertEqual(runs["lightgbm", 90].com_id.iloc[0], "001")
            self.assertEqual(len(errors), 1)
            self.assertIn("Conflicting actual", errors[0])
