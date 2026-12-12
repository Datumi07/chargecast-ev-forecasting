import unittest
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
        self.assertAlmostEqual(float(app.metric[0].value) - float(app.metric[1].value),
                               float(app.metric[2].value), places=2)
