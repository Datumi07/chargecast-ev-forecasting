"""Reconstruct expected evaluation keys, dates and truth independently of score exports."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.models.v21.alignment import methods
from src.models.v21.benchmark import (KEYS, PERIODS, ROOT, TARGET_COLUMNS, WINDOWS, arguments,
                                      check_freeze, metrics, sha256, source_hash)


def check_predictions(path, expected, score):
    actual = pd.read_csv(path, dtype={"com_id": "string"}, parse_dates=["reported_date"])
    actual = actual.set_index(KEYS, verify_integrity=True).sort_index()
    pd.testing.assert_frame_equal(actual[expected.columns], expected)
    if not np.isfinite(actual.y_pred).all() or actual.y_pred.lt(0).any():
        raise ValueError(f"Invalid predictions in {path}")
    matched = actual[actual.matched]
    for key, value in metrics(matched.y_true, matched.y_pred).items():
        np.testing.assert_allclose(score[key], value, rtol=1e-9, atol=1e-12)
    return actual


def timing_comparison(old, new, before, after, **tags):
    """Compare only September forecasts, on the same labeled keys."""
    def load(path):
        df = pd.read_csv(path, dtype={"com_id": "string"}).set_index(KEYS, verify_integrity=True)
        return (df[df.matched] if "matched" in df else df).sort_index()

    prior, current = load(old), load(new)
    pd.testing.assert_series_equal(prior.y_true, current.y_true)
    return dict(**tags, before=json.dumps(before), after=json.dumps(after), n=len(prior),
                before_rmse=metrics(prior.y_true, prior.y_pred)["rmse"],
                after_rmse=metrics(current.y_true, current.y_pred)["rmse"],
                changed_predictions=int((abs(current.y_pred - prior.y_pred) > 1e-8).sum()))


def main():
    args = arguments()
    data, root = Path(args.data), Path(args.output)
    rows, comparisons = [], []
    archive = root.parent / "alignment"
    source = source_hash()
    legacy = pd.read_csv(root / "rolling_legacy/trials.csv")
    for scenario in ("daily_feed", "monthly_report"):
        freeze = check_freeze(data, scenario)
        frames = {}
        for w in WINDOWS:
            f = pd.read_csv(data/scenario/f"features_{w}d.csv.gz", dtype={"com_id":"string"},
                            usecols=KEYS + ["label_ready_at", "forecast_eligible", "recommended_period",
                                            *TARGET_COLUMNS.values()],
                            parse_dates=["reported_date", "label_ready_at"])
            frames[w] = f.set_index(KEYS, verify_integrity=True).sort_index()
        for policy, label in TARGET_COLUMNS.items():
            if scenario == "monthly_report" and policy == "conservative":
                continue
            primary = scenario == "daily_feed" and policy == "baseline"
            for period, (origin, end) in PERIODS.items():
                expected = {}
                for w, f in frames.items():
                    dates = f.index.get_level_values("reported_date")
                    group = f.loc[(dates >= origin) & (dates <= end) & f.forecast_eligible]
                    expected[w] = group[label].where(group.recommended_period).to_frame("y_true")
                common = expected[30].dropna().index.intersection(expected[90].dropna().index)
                for w, f in frames.items():
                    target = expected[w]
                    available = f.loc[common, "label_ready_at"].le(PERIODS["test"][0])
                    chosen = common[available] if period == "validation" else common
                    target["matched"] = target.index.isin(chosen)
                    target["delayed"] = target.index.isin(common.difference(chosen))
                    dates = f.index.get_level_values("reported_date")
                    train_dates = dates[(dates < origin) & f.label_ready_at.le(origin) & f.recommended_period
                                        & f.forecast_eligible & f[label].notna()]
                    for days in ([None, 30, 90] if primary else [None]):
                        base = root / f"fit_{days}d" if days else root
                        first = train_dates.max() - pd.Timedelta(days=days-1) if days else train_dates.min()
                        count = int((train_dates >= first).sum())
                        for name in methods():
                            folder = base/name/scenario/policy/f"{w}d"
                            meta = json.loads((folder/f"{period}_metrics.json").read_text())
                            path = folder/f"{period}_predictions.csv.gz"
                            if (meta["train_rows"] != count or meta["source_sha256"] != source
                                    or meta["freeze_sha256"] != freeze or meta["training_days"] != days
                                    or meta["bounds"] != [str(first.date()), str(train_dates.max().date())]
                                    or meta["prediction_sha256"] != sha256(path)):
                                raise ValueError(f"Stale training or provenance in {folder}")
                            actual = check_predictions(path, target, meta["matched"])
                            if period == "test" and days is None and archive.is_dir():
                                prior = archive / path.relative_to(root)
                                old_meta = json.loads((prior.parent/"test_metrics.json").read_text())
                                comparisons.append(timing_comparison(
                                    prior, path, old_meta["selected_params"], meta["selected_params"],
                                    scenario=scenario, policy=policy, model=name, window=w))
                            if target.delayed.any():
                                late = actual[actual.delayed]
                                np.testing.assert_allclose(meta["delayed"]["rmse"], metrics(late.y_true, late.y_pred)["rmse"])
                        rows.append(dict(scenario=scenario, policy=policy, period=period, lookback=w,
                                         training=days or "all", start=str(first.date()), end=str(train_dates.max().date()),
                                         training_rows=count, forecasts=len(target), scored=len(chosen),
                                         delayed=target.delayed.sum()))
                    if primary:
                        for scope in ("device_specific", "shared"):
                            subset = legacy[(legacy.period==period)&(legacy.window==w)&(legacy.scope==scope)]
                            row = subset[subset.selected.eq(True)].iloc[0]
                            path = root / "rolling_legacy" / f"{period}_{scope}_{w}d.csv.gz"
                            if (row.prediction_sha256 != sha256(path)
                                    or row.original_sha256 != sha256(ROOT/"src/models/poisson.py")
                                    or row.replay_sha256 != sha256(Path(__file__).with_name("legacy_replay.py"))):
                                raise ValueError("Stale rolling replay")
                            check_predictions(path, target, row)
                            if period == "test" and archive.is_dir():
                                prior = archive / path.relative_to(root)
                                old_strength = int(pd.read_csv(prior, nrows=1).strength.iloc[0])
                                comparisons.append(timing_comparison(
                                    prior, path, old_strength, int(row.strength), scenario=scenario,
                                    policy=policy, model="rolling_" + scope, window=w))
    if comparisons:
        pd.DataFrame(comparisons).to_csv(root / "comparison/timing_change.csv", index=False)
    pd.DataFrame(rows).to_csv(root / "comparison/verified_populations.csv", index=False)


if __name__ == "__main__":
    main()
