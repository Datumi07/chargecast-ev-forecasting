"""Separate rolling V1 replay with publication-gated V2 labels. Daily feed baseline only."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.models.poisson import SCOPES, STRENGTHS, forecast_origin
from src.models.v21.benchmark import (KEYS, PERIODS, WINDOWS, ROOT, arguments, check_freeze,
                                       metrics, sha256, source_hash, split_keys)


def replay(frame, dates, window, strengths):
    counts = frame.pivot(index="reported_date", columns="com_id", values="sessions_target")
    ready = frame.pivot(index="reported_date", columns="com_id", values="label_ready_at")
    calendar = pd.date_range(counts.index.min(), counts.index.max())
    if not calendar.equals(counts.index) or len(frame) != counts.size:
        raise ValueError("Expected complete calendar")
    events, releases = counts.to_numpy(float), ready.to_numpy()
    blocks = {(s, scope): [] for s in strengths for scope in SCOPES}
    for day in dates:
        stop = calendar.get_loc(day)
        if stop < window:
            raise ValueError("Insufficient calendar")
        past = slice(stop-window, stop)
        history = np.where(releases[past] <= day.to_datetime64(), events[past], np.nan)
        pred = forecast_origin(history, calendar[past].weekday.to_numpy(), day.weekday(), strengths)
        for key in blocks:
            blocks[key].append(pred[key])
    return {key: pd.DataFrame(values, index=dates, columns=counts.columns)
            for key, values in blocks.items()}


def main():
    args = arguments()
    if (args.scenario, args.target_policy) != ("daily_feed", "baseline"):
        raise ValueError("V1 replay requires daily_feed baseline")
    folder, results = Path(args.data), Path(args.output)
    freeze = check_freeze(folder, args.scenario)
    dest = results / "rolling_legacy"
    dest.mkdir(parents=True, exist_ok=True)
    frames = {}
    for w in WINDOWS:
        frame = pd.read_csv(folder / "daily_feed" / f"features_{w}d.csv.gz",
                            usecols=KEYS + ["sessions_target", "label_ready_at", "forecast_candidate",
                                           "forecast_eligible", "recommended_period"],
                            dtype={"com_id": "string"}, parse_dates=["reported_date", "label_ready_at"])
        frame.loc[~(frame.forecast_eligible & frame.recommended_period), "sessions_target"] = np.nan
        frames[w] = frame
    rows, selected = [], {}
    run_ids = set()
    for period, (start, end) in PERIODS.items():
        dates = pd.date_range(start, end)
        keys = [f.loc[f.reported_date.isin(dates) & f.sessions_target.notna(), KEYS]
                for f in frames.values()]
        common = keys[0].merge(keys[1], on=KEYS, validate="one_to_one")
        for w, frame in frames.items():
            current = frame.loc[frame.reported_date.isin(dates)]
            ref = current[current.forecast_eligible].copy()
            ready, delayed = split_keys(common, ref, period)
            index = pd.MultiIndex.from_frame(ref[KEYS])
            matched = index.isin(pd.MultiIndex.from_frame(ready))
            late = index.isin(pd.MultiIndex.from_frame(delayed))
            truth = ref.sessions_target.to_numpy()
            out = ref[KEYS].assign(y_true=truth, matched=matched, delayed=late)
            primary = results / "poisson/daily_feed/baseline" / f"{w}d"
            path = primary / f"{period}_predictions.csv.gz"
            meta = json.loads((primary / f"{period}_metrics.json").read_text())
            run_ids.add(meta["run_id"])
            if (len(run_ids) != 1 or meta["source_sha256"] != source_hash()
                    or meta["freeze_sha256"] != freeze or meta["prediction_sha256"] != sha256(path)
                    or meta["training_days"] is not None):
                raise ValueError("Incompatible primary run")
            saved = pd.read_csv(path, dtype={"com_id": "string"}, parse_dates=["reported_date"])
            pd.testing.assert_frame_equal(out.sort_values(KEYS).reset_index(drop=True),
                                          saved[out.columns].sort_values(KEYS).reset_index(drop=True))
            published = frame[frame.label_ready_at.le(start) & frame.reported_date.lt(start)]
            fallback = ref.com_id.map(published.groupby("com_id").sessions_target.mean())
            fallback = fallback.fillna(published.sessions_target.mean())
            strengths = STRENGTHS if period == "validation" else sorted({selected[w, s] for s in SCOPES})
            blocks = replay(frame, dates, w, strengths)
            for scope in SCOPES:
                trials = []
                for strength in STRENGTHS if period == "validation" else [selected[w, scope]]:
                    matrix = blocks[strength, scope]
                    i = matrix.index.get_indexer(ref.reported_date)
                    j = matrix.columns.get_indexer(ref.com_id)
                    if min(i.min(), j.min()) < 0:
                        raise ValueError("Missing replay key")
                    direct = matrix.to_numpy()[i, j]
                    pred = np.where(np.isfinite(direct), direct, fallback)
                    score = metrics(truth[matched], pred[matched])
                    row = dict(period=period, window=w, scope=scope, strength=strength,
                               candidates=current.forecast_candidate.sum(), forecasts=len(ref),
                               direct_all=np.isfinite(direct).sum(), direct_n=np.isfinite(direct[matched]).sum(),
                               primary_run=meta["run_id"], replay_sha256=sha256(__file__),
                               original_sha256=sha256(ROOT / "src/models/poisson.py"), **score)
                    trials.append((row, pred, np.isfinite(direct)))
                    rows.append(row)
                best, pred, direct = min(trials, key=lambda t: t[0]["rmse"])
                selected[w, scope] = best["strength"]
                best["selected"] = True
                if late.any():
                    best.update({"delayed_" + k: v for k, v in metrics(truth[late], pred[late]).items()})
                path = dest / f"{period}_{scope}_{w}d.csv.gz"
                out.assign(y_pred=pred, direct=direct, strength=best["strength"]).to_csv(path, index=False)
                best["prediction_sha256"] = sha256(path)
    pd.DataFrame(rows).to_csv(dest / "trials.csv", index=False)


if __name__ == "__main__":
    main()
