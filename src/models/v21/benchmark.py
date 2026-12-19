"""Controlled V2.1 benchmark orchestration; use the frozen data loader.

The model owner supplies an estimator factory and a validation-only grid.
Run from the repository root. No legacy V1 loaders are used.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn

KEYS = ["com_id", "reported_date"]
WINDOWS = (30, 90)
PERIODS = {
    "validation": ("2026-07-01", "2026-08-31"),
    "test": ("2026-09-01", "2026-09-30"),
}
ROOT = Path(__file__).resolve().parents[3]


def sha256(path):
    with Path(path).open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def check_freeze(folder, scenario):
    freeze = json.loads((folder / "FREEZE.json").read_text(encoding="utf-8"))
    if freeze["status"] != "READY_FOR_CONTROLLED_BENCHMARK":
        raise ValueError("Snapshot not approved for controlled benchmark")
    # The original loader is a frozen source file, not a reimplementation.
    source = "src/model_data_v21.py"
    if not (ROOT / source).is_file() or sha256(ROOT / source) != freeze["source_files"][source]:
        raise ValueError("Restore the exact original model_data_v21.py from the audit (see scripts/restore_v21_sources.py)")
    for w in WINDOWS:
        for name in (f"features_{w}d.csv.gz", f"predictors_{w}d.json"):
            rel = f"{scenario}/{name}"
            expected = freeze["artifacts"][rel]
            path = folder / rel
            if path.stat().st_size != expected["size_bytes"] or sha256(path) != expected["sha256"]:
                raise ValueError(f"Frozen artifact mismatch: {rel}. Run git lfs pull.")
    return sha256(folder / "FREEZE.json")


def key_frame(value):
    if isinstance(value, pd.DataFrame):
        out = value.copy()
        if not set(KEYS).issubset(out.columns):
            out = out.reset_index()
    elif isinstance(value, pd.MultiIndex):
        out = value.to_frame(index=False)
        out.columns = KEYS
    else:
        out = pd.DataFrame(list(value), columns=KEYS)
    if out[KEYS].isna().any().any():
        raise ValueError("Null device/date key")
    out["com_id"] = out["com_id"].astype(str)
    out["reported_date"] = pd.to_datetime(out["reported_date"]).dt.normalize()
    if out[KEYS].isna().any().any():
        raise ValueError("Invalid normalized device/date key")
    if out.duplicated(KEYS).any():
        raise ValueError("Duplicate device/date keys")
    return out


def metrics(y, pred):
    y, pred = np.asarray(y, dtype=float), np.asarray(pred, dtype=float)
    if y.shape != pred.shape or not y.size or not np.isfinite(y).all() or not np.isfinite(pred).all():
        raise ValueError("Invalid or empty score arrays")
    if (y < 0).any() or (pred < 0).any():
        raise ValueError("Counts and predictions must be nonnegative")
    err = pred - y
    busy = y >= 4
    return {"n": int(y.size), "rmse": float(np.sqrt(np.mean(err**2))),
            "mae": float(np.mean(np.abs(err))), "bias": float(np.mean(err)),
            "busy_n": int(busy.sum()),
            "busy_rmse": float(np.sqrt(np.mean(err[busy]**2))) if busy.any() else None,
            "busy_underprediction_rate": float(np.mean(err[busy] < 0)) if busy.any() else None}


def score_on_keys(predictions, keys):
    keys = key_frame(keys)[KEYS]
    selected = keys.merge(predictions[KEYS + ["y_true", "y_pred"]], on=KEYS,
                          how="left", validate="one_to_one")
    if selected[["y_true", "y_pred"]].isna().any().any():
        raise ValueError("Missing truth or prediction on shared evaluation keys")
    return metrics(selected.y_true, selected.y_pred)


TARGET_COLUMNS = {"baseline": "sessions_target", "conservative": "target_conservative"}


def prediction_table(candidates, evaluation_keys, pred, target_policy="baseline"):
    """Attach retrospective truth only after prediction and only for audited keys."""
    if target_policy not in TARGET_COLUMNS:
        raise ValueError(f"Unknown target policy: {target_policy}")
    label = TARGET_COLUMNS[target_policy]
    out = key_frame(candidates)
    eligible = key_frame(evaluation_keys)[KEYS]
    pred = np.asarray(pred, dtype=float).reshape(-1)
    if len(out) != len(pred) or not np.isfinite(pred).all():
        raise ValueError("Model outputs do not match candidate rows")
    if label not in out:
        raise ValueError(f"Audited candidate frame is missing target column: {label}")
    truth = eligible.merge(out[KEYS + [label]], on=KEYS, how="left",
                           validate="one_to_one", indicator=True)
    if not truth["_merge"].eq("both").all():
        raise ValueError("Eligible keys without forecasts")
    truth = truth.drop(columns="_merge").rename(columns={label: "y_true"})
    values = pd.to_numeric(truth["y_true"], errors="raise").to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Evaluation keys include invalid selected labels")
    truth["y_true"] = values
    result = out[KEYS].copy()
    result["y_pred"] = np.maximum(pred, 0.0)
    return result.merge(truth, on=KEYS, how="left", validate="one_to_one")


def source_hash():
    # Include uncommitted estimator and protocol changes, independent of Git HEAD.
    paths = ["benchmark.py", "alignment.py", "baselines.py", "ridge.py", "poisson.py", "lightgbm.py", "hurdle.py"]
    return hashlib.sha256("".join(sha256(Path(__file__).with_name(p)) for p in paths).encode()).hexdigest()


def split_keys(shared, candidates, period):
    keys = key_frame(shared)[KEYS]
    if period == "test":
        return keys, keys.iloc[:0]
    release = key_frame(candidates[KEYS + ["label_ready_at"]])
    joined = keys.merge(release, on=KEYS, how="left", validate="one_to_one")
    ready = pd.to_datetime(joined.label_ready_at)
    if ready.isna().any():
        raise ValueError("Missing validation release timestamp")
    available = ready.le(PERIODS["test"][0])
    if not available.any():
        raise ValueError("No validation labels published by final fit")
    return joined.loc[available, KEYS], joined.loc[~available, KEYS]


def training_bounds(frame, origin, policy, days):
    dates = frame.reported_date
    mask = (dates.lt(origin) & frame.label_ready_at.le(origin) & frame.forecast_eligible
            & frame.recommended_period & frame[TARGET_COLUMNS[policy]].notna())
    anchor = dates[mask].max()
    if pd.isna(anchor) or days not in (None, *WINDOWS):
        raise ValueError("No published training labels or invalid duration")
    start = anchor - pd.Timedelta(days=days - 1) if days else dates[mask].min()
    return start, anchor, frame.index[mask & dates.ge(start)]


def prepare(loader, frame, manifest, period, policy, days):
    origin, end = PERIODS[period]
    start, anchor, expected = training_bounds(frame, origin, policy, days)
    span = (pd.Timestamp(origin) - start).days if days else None
    result = loader.prepare_origin(frame, manifest, origin, pd.date_range(origin, end),
                                   training_days=span, target_policy=policy)
    if not expected.equals(result["training"].index):
        raise ValueError("Loader training population differs from published window")
    result["context"] = (id(frame), period, policy, days, tuple(manifest["predictors"]))
    result["bounds"] = [str(start.date()), str(anchor.date())]
    return result


def estimator_settings(estimator):
    if hasattr(estimator, "steps"):
        return {name: estimator_settings(step) for name, step in estimator.steps}
    params = estimator.get_params(deep=False)
    return {k: getattr(v, "__name__", v) for k, v in params.items()}


def fit_period(loader, frame, manifest, period, model, scenario, window, policy,
               factory, grid, shared, raw_predictor=None, prepared=None, training_days=None):
    origin, end = PERIODS[period]
    dates = pd.date_range(origin, end)
    print(f"[{model} {window}d {period}] Preparing origin {origin}", flush=True)
    if period == "test" and len(grid) != 1:
        raise ValueError("Test requires one locked setting")
    if prepared is not None:
        context = (id(frame), period, policy, training_days, tuple(manifest["predictors"]))
        if (prepared.get("context") != context or manifest["scenario"] != scenario
                or manifest["session_history_days"] != window):
            raise ValueError("Stale prepared context")
        train = prepared["training"]
        if not train.y_selected.equals(train[TARGET_COLUMNS[policy]]):
            raise ValueError("Incorrect training target")
        for key in ("X_train", "X_predict"):
            if list(prepared[key]) != prepared["preprocessor"].output_columns:
                raise ValueError("Incorrect prepared predictors")
    elif training_days:
        raise ValueError("Restricted fits require published window preparation")
    prepared = prepared or loader.prepare_origin(
        frame, manifest, fit_origin=pd.Timestamp(origin), prediction_dates=dates,
        training_days=None, model="ridge" if raw_predictor or model == "hurdle" else model, target_policy=policy)
    required = {"training", "candidates", "preprocessor", "X_train", "X_predict", "evaluation_keys"}
    if not isinstance(prepared, dict) or not required.issubset(prepared):
        raise TypeError("Audited prepare_origin must return a dictionary with training, candidates, preprocessor, X_train, X_predict, evaluation_keys")
    train = prepared["training"]
    candidates = prepared["candidates"]
    X_train = prepared["X_train"]
    X_predict = prepared["X_predict"]
    eval_keys = prepared["evaluation_keys"]
    if not isinstance(train, pd.DataFrame) or not isinstance(candidates, pd.DataFrame):
        raise TypeError("Audited loader training and candidates must be DataFrames")
    train_dates = pd.to_datetime(train["reported_date"])
    ready = pd.to_datetime(train["label_ready_at"])
    if train.empty or train_dates.isna().any() or ready.isna().any():
        raise ValueError("Invalid training dates")
    if (train_dates >= pd.Timestamp(origin)).any() or (ready > pd.Timestamp(origin)).any():
        raise ValueError("Training label leakage")
    if (train_dates < pd.Timestamp("2026-02-01")).any():
        raise ValueError("Pre-February targets are outside the frozen training contract")
    key_frame(train)
    candidate_keys = key_frame(candidates)[KEYS]
    if not candidate_keys["reported_date"].isin(dates).all():
        raise ValueError("Forecast candidate outside prediction period")
    if len(X_train) != len(train) or len(X_predict) != len(candidates):
        raise ValueError("Loader returned inconsistent matrix lengths")
    for matrix, rows in ((X_train, train), (X_predict, candidates)):
        if isinstance(matrix, pd.DataFrame) and not matrix.index.equals(rows.index):
            raise ValueError("Loader matrix row order differs from source rows")
        if isinstance(matrix, pd.DataFrame) and (set(TARGET_COLUMNS.values()) | {"y_selected", "y_true"}) & set(matrix.columns):
            raise ValueError("Target leakage into model features")
    if not grid:
        raise ValueError("Empty hyperparameter grid")
    y_train = train["y_selected"].to_numpy(dtype=float)
    if not np.isfinite(y_train).all() or (y_train < 0).any():
        raise ValueError("Invalid training targets")
    shared, delayed = split_keys(shared, candidates, period)
    if raw_predictor:
        allowed = KEYS + manifest["predictors"]
        history = train[allowed + ["y_selected"]]
        features = candidates[allowed]
    trials, best = [], None
    for params in grid:
        start = time.perf_counter()
        if raw_predictor:
            pred, sources = raw_predictor(history, features, features, manifest, params)
            out = prediction_table(candidates, eval_keys, pred, policy)
            origins = candidate_keys.assign(prediction_source=np.asarray(sources))
            out = out.merge(origins, on=KEYS, how="left", validate="one_to_one")
        else:
            estimator = factory(params)
            estimator.fit(X_train, y_train)
            out = prediction_table(candidates, eval_keys, estimator.predict(X_predict), policy)
        score = score_on_keys(out, shared)
        trial = {"params": params, "seconds": time.perf_counter() - start, **score}
        print(f"[{model} {window}d {period}] {params}: RMSE={score['rmse']:.6f}, n={score['n']}", flush=True)
        if not raw_predictor:
            trial["estimator"] = estimator_settings(estimator)
            fitted = estimator.steps[-1][1] if hasattr(estimator, "steps") else estimator
            if getattr(fitted, "n_iter_", None) is not None:
                trial["iterations"] = int(fitted.n_iter_)
            if hasattr(fitted, "booster_"):
                trial["booster"] = fitted.booster_.params
        trials.append(trial)
        if best is None or score["rmse"] < best[0]["rmse"]:
            best = (trial, out)
    chosen, out = best
    shared_keys = key_frame(shared)[KEYS].assign(matched=True)
    out = out.merge(shared_keys, on=KEYS, how="left", validate="one_to_one")
    out["matched"] = out["matched"].eq(True)
    out["delayed"] = pd.MultiIndex.from_frame(out[KEYS]).isin(pd.MultiIndex.from_frame(delayed))
    out = out.assign(model=model, scenario=scenario, window=window,
                     fit_origin=origin, target_policy=policy)
    date_mask = pd.to_datetime(frame["reported_date"]).isin(dates)
    period_rows = frame.loc[date_mask]
    coverage = {"period_device_days": int(date_mask.sum()),
                "predictions": len(out), "scored_eligible": int(out.y_true.notna().sum()),
                "scored_matched": int(out.matched.sum())}
    for col in ("forecast_candidate", "forecast_eligible"):
        if col not in period_rows:
            raise ValueError(f"Missing coverage column: {col}")
        values = period_rows[col]
        if not values.isin([True, False, 0, 1]).all():
            raise ValueError(f"Invalid coverage flag: {col}")
        coverage[col] = int(values.sum())
    if len(out) != coverage["forecast_eligible"]:
        raise ValueError("Forecast count differs from audited history-eligible population")
    coverage["candidate_without_prediction"] = coverage["forecast_candidate"] - len(out)
    if coverage["candidate_without_prediction"] < 0:
        raise ValueError("Predictions exceed candidate population")
    all_score = metrics(out.loc[out.y_true.notna(), "y_true"],
                        out.loc[out.y_true.notna(), "y_pred"])
    summary = {"matched": score_on_keys(out, shared), "all_eligible": all_score,
        "coverage": coverage, "train_rows": len(train),
        "train_first_date": str(train_dates.min().date()),
        "train_last_date": str(train_dates.max().date()),
        "latest_label_ready_at": str(ready.max()),
        "predictors": manifest["predictors"], "trials": trials}
    summary.update(training_days=training_days, bounds=prepared.get("bounds"),
                   source_sha256=source_hash(), selection_cutoff=PERIODS["test"][0],
                   delayed=score_on_keys(out, delayed) if len(delayed) else None)
    summary["published_rows_in_last_days"] = {
        str(days): int(train_dates.ge(pd.Timestamp(origin) - pd.Timedelta(days=days)).sum())
        for days in WINDOWS}
    if raw_predictor:
        matched_out = out.loc[out.matched]
        direct = matched_out.loc[matched_out.prediction_source.eq("direct")]
        summary["baseline_sources_all"] = {str(k): int(v) for k, v in out.prediction_source.value_counts().items()}
        summary["baseline_sources_matched"] = {str(k): int(v) for k, v in matched_out.prediction_source.value_counts().items()}
        summary["direct_only_matched"] = metrics(direct.y_true, direct.y_pred) if len(direct) else None
        summary["direct_coverage_matched"] = len(direct) / len(matched_out)
    return chosen["params"], out, summary


def load_context(args):
    folder = Path(args.data).resolve()
    print(f"Verifying frozen inputs: {args.scenario}", flush=True)
    freeze_hash = check_freeze(folder, args.scenario)
    from src import model_data_v21 as loader
    frames = {}
    for w in WINDOWS:
        print(f"Loading {args.scenario} {w}d features", flush=True)
        frames[w] = loader.load_features(folder, args.scenario, w)
    print("Computing shared validation/test keys", flush=True)
    # Both lookbacks must use an identical scored population per period.
    shared = {p: loader.shared_evaluation_keys(list(frames.values()),
                   pd.date_range(*PERIODS[p]), target_policy=args.target_policy)
              for p in PERIODS}
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    return loader, frames, shared, freeze_hash, commit


def run(model, factory, grid, args, raw_predictor=None, context=None, run_id=None):
    loader, frames, shared, freeze_hash, commit = context if context is not None else load_context(args)
    selected = {}
    for w in WINDOWS:
        frame, manifest = frames[w]
        dest = Path(args.output) / model / args.scenario / args.target_policy / f"{w}d"
        dest.mkdir(parents=True, exist_ok=True)
        selected[w], out, summary = fit_period(loader, frame, manifest, "validation",
                model, args.scenario, w, args.target_policy, factory, grid, shared["validation"], raw_predictor)
        summary.update(run_id=run_id, selected_params=selected[w], freeze_sha256=freeze_hash, git_commit=commit,
                       sklearn_version=sklearn.__version__, scenario=args.scenario,
                       target_policy=args.target_policy, window=w)
        out.to_csv(dest / "validation_predictions.csv.gz", index=False)
        summary["prediction_sha256"] = sha256(dest / "validation_predictions.csv.gz")
        (dest / "validation_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    # All window-specific choices are fixed before any test model is scored.
    for w in WINDOWS:
        frame, manifest = frames[w]
        dest = Path(args.output) / model / args.scenario / args.target_policy / f"{w}d"
        _, out, summary = fit_period(loader, frame, manifest, "test",
                model, args.scenario, w, args.target_policy, factory, [selected[w]], shared["test"], raw_predictor)
        out.to_csv(dest / "test_predictions.csv.gz", index=False)
        summary.update(run_id=run_id, selected_params=selected[w], freeze_sha256=freeze_hash, git_commit=commit,
                       sklearn_version=sklearn.__version__, scenario=args.scenario,
                       target_policy=args.target_policy, window=w)
        summary["prediction_sha256"] = sha256(dest / "test_predictions.csv.gz")
        (dest / "test_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"{model} {w}d: {summary['matched']}")


def arguments(training_option=False):
    parser = argparse.ArgumentParser(description="Frozen ChargeCast V2.1 benchmark")
    if training_option:
        parser.add_argument("--training-days", type=int, choices=WINDOWS)
    parser.add_argument("--data", default=str(ROOT / "data/processed/lifecycle_v2_1"))
    parser.add_argument("--output", default=str(ROOT / "reports/benchmark_v21/released"))
    parser.add_argument("--scenario", choices=["daily_feed", "monthly_report"], default="daily_feed")
    parser.add_argument("--target-policy", choices=["baseline", "conservative"], default="baseline")
    return parser.parse_args()
