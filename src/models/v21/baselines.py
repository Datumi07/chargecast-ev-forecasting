"""Historical benchmarks using only the frozen as-of features.

lag7: recorded count seven days earlier, when available.
mean7: mean of observed days in the trailing seven calendar days.
Both use the same fit-origin-only fallback: device training mean, then
global training mean. Missing targets are never synthesized.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.models.v21.benchmark import KEYS, arguments, key_frame, load_context, run

METHODS = {
    "lag7": ("lag_7", "lag_7_missing"),
    "mean7": ("mean_sessions_7", "valid_days_7"),
}


def historical_prediction(train, candidates, frame, manifest, params):
    method = params["method"]
    value_col, availability_col = METHODS[method]
    if not {value_col, availability_col}.issubset(manifest["predictors"]):
        raise ValueError("Historical features must be in the frozen predictor manifest")

    keys = key_frame(candidates)[KEYS]
    dates = pd.to_datetime(frame["reported_date"]).dt.normalize()
    raw = key_frame(frame.loc[dates.isin(keys.reported_date), KEYS + [value_col, availability_col]])
    aligned = keys.merge(raw, on=KEYS, how="left", validate="one_to_one", indicator=True)
    if not aligned["_merge"].eq("both").all():
        raise ValueError("Baseline candidate missing from raw feature table")

    value = pd.to_numeric(aligned[value_col], errors="raise").to_numpy(dtype=float)
    flag = pd.to_numeric(aligned[availability_col], errors="raise").to_numpy(dtype=float)
    if np.isinf(value).any() or np.isinf(flag).any() or np.any(value[np.isfinite(value)] < 0):
        raise ValueError("Invalid historical feature")
    valid_flag = flag[np.isfinite(flag)]
    if method == "lag7":
        if not np.isin(valid_flag, [0, 1]).all():
            raise ValueError("Invalid lag missing flag")
        available = flag == 0
    else:
        if not np.isin(valid_flag, np.arange(8)).all():
            raise ValueError("Invalid seven-day coverage count")
        available = flag > 0
    direct = available & np.isfinite(value)

    hist = key_frame(train)[KEYS + ["y_selected"]]
    y = pd.to_numeric(hist.y_selected, errors="raise")
    if not len(y) or not np.isfinite(y).all() or (y < 0).any():
        raise ValueError("Invalid training fallback labels")
    device_mean = hist.assign(y_selected=y).groupby("com_id")["y_selected"].mean()
    per_device = keys.com_id.map(device_mean).to_numpy(dtype=float)
    known_device = np.isfinite(per_device)
    fallback = np.where(known_device, per_device, float(y.mean()))
    pred = np.where(direct, value, fallback)
    source = np.where(direct, "direct", np.where(known_device, "device_train_mean", "global_train_mean"))
    return pred, source


def run_baselines(args, context=None):
    if context is None:
        context = load_context(args)
    for method in METHODS:
        run(method, None, [{"method": method}], args,
            raw_predictor=historical_prediction, context=context)


if __name__ == "__main__":
    run_baselines(arguments())
