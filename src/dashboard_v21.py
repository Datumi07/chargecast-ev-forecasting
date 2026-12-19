"""Read-only V2.1 dashboard. No model imports or training dependencies."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports/benchmark_v21"
RELEASE = REPORTS / "released/comparison/daily_feed/baseline"
NAMES = {
    "lightgbm": "LightGBM",
    "hurdle": "Hurdle Ridge",
    "ridge": "Ridge",
    "poisson": "Poisson",
    "mean7": "Mean-7",
    "lag7": "Lag-7",
}
KEYS = ["com_id", "reported_date"]
SCORES = ["rmse", "mae", "bias", "busy_rmse", "busy_underprediction_rate"]


def catalog():
    main = pd.read_csv(RELEASE / "metrics.csv")
    extra = pd.read_csv(REPORTS / "hurdle/daily_feed/baseline/summary.csv")
    df = pd.concat(
        [
            main[main.model.isin(set(NAMES) - {"hurdle"})].assign(source="Released"),
            extra[extra.model.eq("hurdle")].assign(source="Supplemental"),
        ]
    )
    df = df.query("scenario == 'daily_feed' and target_policy == 'baseline'").copy()
    keys = ["period", "model", "window"]
    expected = pd.MultiIndex.from_product([["validation", "test"], NAMES, [30, 90]])
    if len(df) != len(expected) or len(expected.difference(pd.MultiIndex.from_frame(df[keys]))):
        raise ValueError("Missing or duplicate model and window combinations.")
    if df.groupby("period").n.nunique().ne(1).any() or df[["n", "rmse", "mae"]].isna().any().any():
        raise ValueError("Inconsistent benchmark populations or missing scores.")
    segments = pd.read_csv(RELEASE / "segments.csv").query("grouping == 'all' and segment == 'all'")
    population = segments[segments.model == "lightgbm"][["period", "window", "devices"]]
    df = df.merge(population, on=["period", "window"], validate="many_to_one")
    baseline = df[df.model == "mean7"][["period", "window", "rmse"]].rename(columns={"rmse": "ref"})
    df = df.merge(baseline, on=["period", "window"], validate="many_to_one")
    df["gain"] = 100 * (1 - df.rmse / df.ref)
    df["Method"] = df.model.map(NAMES)
    return df


def measures(df):
    y = df.y_true
    err = df.y_pred - y
    busy = err[y >= 4]
    return {
        "n": len(df),
        "rmse": np.sqrt(err.pow(2).mean()),
        "mae": err.abs().mean(),
        "bias": err.mean(),
        "busy_n": len(busy),
        "busy_rmse": np.sqrt(busy.pow(2).mean()),
        "busy_underprediction_rate": busy.lt(0).mean(),
    }


def folder(root, name, window):
    base = "hurdle_comparison" if name == "hurdle" else "integration/released"
    return root / base / name / "daily_feed/baseline" / f"{window}d"


def signature(root):
    files = [
        folder(root, m, w) / f
        for m in NAMES
        for w in (30, 90)
        for f in ("test_predictions.csv.gz", "test_metrics.json")
    ]
    files.extend(
        [
            RELEASE / "metrics.csv",
            RELEASE / "segments.csv",
            REPORTS / "hurdle/daily_feed/baseline/summary.csv",
        ]
    )
    return tuple((str(p), p.stat().st_mtime_ns, p.stat().st_size) for p in files if p.is_file())


def align(reference, current):
    if not reference.index.equals(current.index) or not reference.equals(current):
        raise ValueError("Device dates or recorded counts disagree across runs.")


def merge_truth(known, current):
    """Check all shared observations, including device days outside the benchmark."""
    observed = current.dropna()
    if known is None:
        return observed
    shared = observed.index.intersection(known.index)
    if not observed.loc[shared].eq(known.loc[shared]).all():
        raise ValueError("Conflicting actual counts for the same device and date.")
    return known.combine_first(observed)


def read_run(path, row, freeze):
    meta = json.loads((path / "test_metrics.json").read_text(encoding="utf8"))
    file = path / "test_predictions.csv.gz"
    if (
        meta["prediction_sha256"] != hashlib.sha256(file.read_bytes()).hexdigest()
        or meta["freeze_sha256"] != freeze
        or not meta["run_id"]
        or not meta["git_commit"]
        or meta["scenario"] != "daily_feed"
        or meta["target_policy"] != "baseline"
        or meta["window"] != row.window
        or meta.get("training_days") is not None
    ):
        raise ValueError("Run metadata or prediction checksum mismatch.")
    df = pd.read_csv(file, dtype={"com_id": str}, parse_dates=["reported_date"])
    if (
        df[KEYS].isna().any().any()
        or df.duplicated(KEYS).any()
        or not df.reported_date.between("2026-09-01", "2026-09-30").all()
        or not df.model.eq(row.model).all()
        or not df.window.eq(row.window).all()
        or not df.scenario.eq(row.scenario).all()
        or not df.target_policy.eq(row.target_policy).all()
        or not df.fit_origin.eq("2026-09-01").all()
        or df.matched.dtype != bool
        or not np.isfinite(df.y_pred).all()
        or df.y_pred.lt(0).any()
    ):
        raise ValueError("Invalid keys, predictions or dates.")
    actual = df.y_true.dropna()
    if not np.isfinite(actual).all() or actual.lt(0).any() or actual.mod(1).ne(0).any():
        raise ValueError("Recorded starts must be nonnegative integer counts.")
    if pd.notna(row.predictions) and (
        len(df) != row.predictions or len(actual) != row.scored_eligible
    ):
        raise ValueError("Forecast or observation coverage differs from the release.")
    matched = df[df.matched]
    if (
        not np.isfinite(matched.y_true).all()
        or matched.y_true.lt(0).any()
        or matched.com_id.nunique() != row.devices
    ):
        raise ValueError("Invalid matched observations.")
    for key, score in measures(matched).items():
        if not np.isclose(score, getattr(row, key), atol=1e-6, rtol=0):
            raise ValueError(f"{key} differs from the published result.")
    return df.set_index(KEYS).sort_index(), meta


@st.cache_data(show_spinner=False)
def load_data(root, files):
    scores = catalog()
    freeze = scores.freeze_sha256.dropna().unique().item()
    runs, notices, origins, groups = {}, [], {}, {}
    truth = known = None
    for row in scores[scores.period.eq("test")].itertuples():
        key = (row.model, row.window)
        path = folder(root, *key)
        if not (path / "test_predictions.csv.gz").is_file():
            continue
        try:
            df, meta = read_run(path, row, freeze)
            current = df.loc[df.matched, "y_true"]
            if truth is not None:
                align(truth, current)
            updated = merge_truth(known, df["y_true"])
            group = (meta["run_id"], meta["source_sha256"], meta["git_commit"])
            if groups.setdefault(row.source, group) != group:
                raise ValueError("Mixed run provenance.")
            truth, known = current, updated
            columns = ["y_pred", "y_true", "matched"]
            if row.model == "mean7" and "prediction_source" in df:
                columns.append("prediction_source")
            runs[key] = df[columns].reset_index()
            origins[key] = group
        except (ValueError, OSError, KeyError, TypeError, AttributeError, EOFError) as exc:
            notices.append(f"{row.Method} {row.window}d · {exc}")
    return scores, runs, notices, origins


def daily_totals(df):
    return (
        df.groupby("reported_date")
        .agg(Actual=("y_true", "sum"), Forecast=("y_pred", "sum"), Devices=("com_id", "size"))
        .rename_axis("Date")
        .reset_index()
    )


def describe(pred, actual):
    gap = pred - actual
    if abs(gap) < 0.005:
        return "The forecast matched the recorded count to two decimals."
    return f"The forecast was {abs(gap):,.2f} starts {'above' if gap > 0 else 'below'} the recorded count."


def alert_outcome(df):
    busy, alert = df.y_true.ge(4), df.y_pred.ge(4)
    return np.select(
        [df.y_true.isna(), busy & alert, busy, alert],
        ["Unknown", "Detected", "Missed", "False alert"],
        default="Below threshold",
    )
