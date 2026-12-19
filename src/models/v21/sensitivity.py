"""Compare separate benchmark runs on the exact same labeled device-days."""
import json
import subprocess
from pathlib import Path

import pandas as pd

from src.models.v21.alignment import methods
from src.models.v21.benchmark import KEYS, PERIODS, ROOT, WINDOWS, arguments, check_freeze, metrics, sha256, source_hash
from src.models.v21.p0 import matched_predictions

def common_predictions(frames):
    combined = None
    for name, frame in frames.items():
        part = frame[KEYS + ["y_true", "y_pred"]].rename(columns={"y_pred": name})
        if combined is None:
            combined = part
        else:
            combined = combined.merge(part, on=KEYS, validate="one_to_one", suffixes=("", "_other"))
            if combined.empty or not combined.y_true.eq(combined.pop("y_true_other")).all():
                raise ValueError("Missing common population or inconsistent selected labels")
    return combined.sort_values(KEYS).reset_index(drop=True)


def verified_run(path, expected, runs, run):
    summary = json.loads(path.with_name(path.name.replace("_predictions.csv.gz", "_metrics.json")).read_text())
    if (any(summary.get(k) != v for k, v in expected.items())
            or sha256(path) != summary["prediction_sha256"]
            or runs.setdefault(run, summary["run_id"]) != summary["run_id"]):
        raise ValueError(f"Stale or mixed experiment: {path}")
    return matched_predictions(path)


def main():
    args = arguments()
    root = Path(args.output)
    runs = {"all": (None, "daily_feed", "baseline"),
            "30d": (30, "daily_feed", "baseline"),
            "90d": (90, "daily_feed", "baseline"),
            "monthly": (None, "monthly_report", "baseline"),
            "conservative": (None, "daily_feed", "conservative")}
    freeze = check_freeze(Path(args.data), "daily_feed")
    check_freeze(Path(args.data), "monthly_report")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    source = source_hash()
    run_ids = {}
    rows, durations = [], []
    for period in PERIODS:
        reference = None
        for name in methods():
            for window in WINDOWS:
                frames = {}
                for run, (days, scenario, policy) in runs.items():
                    base = root / f"fit_{days}d" if days else root
                    path = base / name / scenario / policy / f"{window}d" / f"{period}_predictions.csv.gz"
                    expected = dict(scenario=scenario, target_policy=policy, training_days=days,
                                    freeze_sha256=freeze, git_commit=commit, source_sha256=source, window=window)
                    frames[run] = verified_run(path, expected, run_ids, run)
                for run in ("all", "30d", "90d"):
                    frame = frames[run]
                    if not frame[KEYS + ["y_true"]].equals(frames["all"][KEYS + ["y_true"]]):
                        raise ValueError("Training duration changed evaluation population")
                    durations.append(dict(period=period, model=name, lookback=window,
                                          training=run, **metrics(frame.y_true, frame.y_pred)))
                common = common_predictions(frames)
                actual = common[KEYS + ["y_true"]]
                if reference is None:
                    reference = actual
                elif not reference.equals(actual):
                    raise ValueError("Sensitivity keys or actuals differ between methods")
                for run in runs:
                    rows.append(dict(period=period, model=name, window=window, run=run,
                                     **metrics(common.y_true, common[run])))
    pd.DataFrame(durations).to_csv(root / "comparison/training_history.csv", index=False)
    pd.DataFrame(rows).to_csv(root / "comparison/common_sensitivity.csv", index=False)


if __name__ == "__main__":
    main()
