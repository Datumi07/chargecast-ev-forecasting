"""Prevent accidental staging of row-level report exports, even with git add -f."""
from pathlib import Path
import os
import subprocess
import unittest


ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless((ROOT / ".git").exists(), "Requires a Git checkout")
class ReportExports(unittest.TestCase):
    def test_generated_exports_are_untracked(self):
        tracked = subprocess.check_output(
            ["git", "ls-files", "-z", "--", "results/"], cwd=ROOT
        )
        result = subprocess.run(
            ["git", "-c", f"core.excludesFile={os.devnull}", "check-ignore", "--no-index", "-z", "--stdin"],
            input=tracked, stdout=subprocess.PIPE, cwd=ROOT,
        )
        self.assertIn(result.returncode, (0, 1))
        ignored = set(result.stdout.decode().split("\0")) - {""}
        self.assertFalse(ignored, f"Move generated exports to outputs/: {sorted(ignored)}")
