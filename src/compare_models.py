"""Score the exported models on identical September device-day keys."""
import os
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
KEYS = ["com_id", "reported_date"]


def report_dir():
    return ROOT / ("reports/modeling" if os.environ.get("CHARGECAST_REFIT") == "1" else "reports")


def load_matched_forecasts():
    poisson = pd.read_csv(report_dir() / "poisson/forecasts.csv", dtype={"com_id": str})
    poisson = poisson.loc[(poisson.split == "test") & (poisson.history_days == 90) &
                          (poisson.training_scope == "device_specific")]
    ridge = pd.read_csv(report_dir() / "ridge/forecasts.csv.gz", dtype={"com_id": str})
    candidates = {"poisson_local90": poisson, "ridge": ridge}
    if os.environ.get("CHARGECAST_REFIT") == "1":
        replay = pd.read_csv(ROOT / "reports/modeling/replay.csv.gz", dtype={"com_id": str})
        for name in ("lightgbm_fixed", "lag7", "mean7"):
            candidates[name] = replay.rename(columns={name: "y_pred"})
    else:
        archive = pd.read_csv(ROOT / "reports/lightgbm/data/forecasts_september.csv.gz",
                              dtype={"com_id": str})
        candidates["lightgbm_fixed"] = archive.loc[
            (archive.model == "lightgbm_l2") & (archive.training_mode == "fixed_train_feb_aug")
            & (archive.window_days == 30)]
        for name in ("lag7", "mean7"):
            candidates[name] = archive.loc[archive.model == "baseline_" + name]
    combined = None
    coverage = []
    for name, frame in candidates.items():
        usable = frame[KEYS + ["y_true", "y_pred"]].dropna()
        assert not usable.duplicated(KEYS).any()
        coverage.append({"model": name, "available_rows": len(usable)})
        usable = usable.rename(columns={"y_pred": name})
        if combined is None:
            combined = usable
        else:
            combined = combined.merge(usable, on=KEYS, suffixes=("", "_check"), validate="one_to_one")
            assert combined.y_true.eq(combined.pop("y_true_check")).all()
    return combined, coverage, list(candidates)


def main():
    combined, coverage, candidates = load_matched_forecasts()
    results = []
    for name in candidates:
        error = combined[name] - combined.y_true
        busy = error[combined.y_true >= 4]
        results.append({"model": name, "rows": len(error), "mae": error.abs().mean(),
                        "rmse": np.sqrt(error.pow(2).mean()), "busy_rows": len(busy),
                        "busy_rmse": np.sqrt(busy.pow(2).mean()), "busy_bias": busy.mean(),
                        "busy_under_rate": (busy < 0).mean()})
    output = report_dir() / "comparison"
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).to_csv(output / "metrics.csv", index=False)
    pd.DataFrame(coverage).to_csv(output / "coverage.csv", index=False)
    print(pd.DataFrame(results).to_string(index=False))


if __name__ == "__main__":
    main()
