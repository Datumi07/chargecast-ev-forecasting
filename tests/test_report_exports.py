"""Prevent accidental staging of row-level report exports, even with git add -f."""
from pathlib import Path
import os
import subprocess
import unittest


ROOT = Path(__file__).resolve().parents[1]
LEGACY = {
    "reports/poisson/forecasts.csv",
    "reports/poisson/device_fit_failures.csv",
    "reports/poisson/alternative/forecasts.csv",
    "reports/poisson/alternative/fit_audit.csv",
}


@unittest.skipUnless((ROOT / ".git").exists(), "Requires a Git checkout")
class ReportExports(unittest.TestCase):
    def test_only_legacy_exports_are_tracked(self):
        tracked = subprocess.check_output(
            ["git", "ls-files", "-z", "--", "reports/"], cwd=ROOT
        )
        result = subprocess.run(
            ["git", "-c", f"core.excludesFile={os.devnull}", "check-ignore", "--no-index", "-z", "--stdin"],
            input=tracked, stdout=subprocess.PIPE, cwd=ROOT,
        )
        self.assertIn(result.returncode, (0, 1))
        ignored = set(result.stdout.decode().split("\0")) - {""}
        self.assertFalse(ignored - LEGACY, f"Move generated exports to outputs/: {sorted(ignored - LEGACY)}")
