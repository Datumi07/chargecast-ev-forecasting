"""Run the published comparison from saved forecasts or refit all primary pipelines."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refit", action="store_true", help="Train from the daily panel")
    parser.add_argument("--raw", type=Path, help="Rebuild panel from workbooks and refit")
    args = parser.parse_args()
    refit = args.refit or args.raw is not None
    env = dict(os.environ, CHARGECAST_REFIT=str(int(refit)), MPLBACKEND="Agg",
               OPENBLAS_NUM_THREADS="2", PYTHONUTF8="1")

    def run(*command):
        print("Running", *command, flush=True)
        subprocess.run([sys.executable, *command], cwd=ROOT, env=env, check=True)

    if args.raw:
        run("src/prepare_data.py", "--raw", str(args.raw.resolve()))
    if refit:
        run("src/check_features.py")
        run("src/build_features.py")
        run("src/poisson_forecast.py")
        run("src/run_ridge.py")
        run("team_b_lightgbm/training/fixed_train/evaluate_final_test.py")
    run("src/compare_models.py")
    run("src/plot_results.py")
    run("src/build_report.py")


if __name__ == "__main__":
    main()
