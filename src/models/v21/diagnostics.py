"""Recheck forecasts, then stratify by the same as-of 30-day history for every method."""
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.models.v21.alignment import methods
from src.models.v21.benchmark import KEYS, ROOT, WINDOWS, arguments, check_freeze, metrics
from src.models.v21.p0 import compare, matched_predictions


def panel_summary(folder, dest):
    records = []
    for version, path in [("v1", folder.parent / "daily_panel.csv.gz"),
                          ("v21", folder / "daily_panel_v21.csv.gz")]:
        cols = KEYS + ["sessions_target", "coverage_status"]
        if version == "v21":
            cols.append("target_conservative")
        df = pd.read_csv(path, usecols=cols, dtype={"com_id": "string"})
        df["month"] = df.reported_date.str[:7]
        for month, data in [("all", df), *df.groupby("month")]:
            y = data.sessions_target
            by_id = data.groupby("com_id").sessions_target
            records.append(dict(panel=version, month=month, devices=data.com_id.nunique(),
                                labeled_devices=by_id.count().gt(0).sum(), rows=len(y), n=y.count(),
                                missing=y.isna().sum(), zeros=y.eq(0).sum(), mean=y.mean(),
                                variance=y.var(ddof=0), maximum=y.max(),
                                mixture_zero=(np.exp(-by_id.mean()) * by_id.count()).sum() / y.count(),
                                withheld=y.count()-data.target_conservative.count() if version=="v21" else None))
        df.groupby(["month", "coverage_status"]).size().to_csv(dest / f"{version}_coverage.csv")
    pd.DataFrame(records).to_csv(dest / "panels.csv", index=False)


def diagnostics(data):
    y, p = data.y_true, data.y_pred
    error = (p - y).abs()
    delta = data.groupby("com_id").y_pred.diff().abs()
    consecutive = data.groupby("com_id").reported_date.diff().eq(pd.Timedelta(days=1))
    return dict(**metrics(y, p), devices=data.com_id.nunique(), p99_abs=error.quantile(.99),
                max_abs=error.max(), max_pred=p.max(), mean_daily_change=delta[consecutive].mean(),
                pairs=consecutive.sum(), observed_zero=y.eq(0).mean(),
                poisson_zero=np.exp(-p).mean(),
                pearson_mean=(error**2 / p).mean() if p.min() > 0 else None)


def paired_blocks(losses, reference):
    """Resample whole weeks of dates with all devices and models kept together."""
    calendar = pd.date_range(losses.index.min(), losses.index.max())
    days = losses.groupby(level=0).sum().reindex(calendar, fill_value=0)
    n = losses.groupby(level=0).size().reindex(calendar, fill_value=0).to_numpy()
    starts = np.random.default_rng(42).integers(len(n), size=(2000, (len(n) + 6) // 7))
    idx = ((starts[:, :, None] + np.arange(7)) % len(n)).reshape(2000, -1)[:, :len(n)]
    rmse = np.sqrt(days.to_numpy()[idx].sum(axis=1) / n[idx].sum(axis=1)[:, None])
    delta = rmse - rmse[:, [days.columns.get_loc(reference)]]
    return pd.DataFrame(np.quantile(delta, [.025, .975], axis=0).T,
                        index=days.columns, columns=["lower", "upper"]).assign(reference=reference)


def main():
    args = arguments(training_option=True)
    folder = Path(args.data)
    args.output = Path(args.output)
    if args.training_days:
        args.output /= f"fit_{args.training_days}d"
    dest = args.output / "comparison" / args.scenario / args.target_policy
    freeze = check_freeze(folder, args.scenario)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    result = compare(args, freeze, commit, methods(), "metrics.csv")
    if not args.training_days and args.scenario == "daily_feed" and args.target_policy == "baseline":
        panel_summary(folder, dest)
    history = pd.read_csv(folder / args.scenario / "features_30d.csv.gz",
                          usecols=KEYS + ["valid_days_30", "mean_sessions_30"],
                          dtype={"com_id": "string"}, parse_dates=["reported_date"])
    history = history.loc[history.reported_date.ge("2026-07-01")].copy()
    history["activity"] = pd.cut(history.mean_sessions_30, [-1, .5, 2, np.inf],
                                 labels=["<=0.5", "(0.5,2]", ">2"])
    history["history"] = pd.cut(history.valid_days_30, [1, 7, 21, 30],
                                labels=["2-7", "8-21", "22-30"])
    rows, intervals = [], []
    losses = {}
    for row in result.itertuples():
        path = args.output / row.model / args.scenario / args.target_policy / f"{row.window}d"
        data = matched_predictions(path / f"{row.period}_predictions.csv.gz")
        data = data.merge(history, on=KEYS, how="left", validate="one_to_one")
        if data[["activity", "history"]].isna().any().any():
            raise ValueError("Unclassified matched history")
        tag = dict(period=row.period, model=row.model, window=row.window)
        indexed = data.set_index(KEYS)
        losses.setdefault(row.period, {})[f"{row.model}_{row.window}"] = (
            indexed.y_pred - indexed.y_true) ** 2
        rows.append(dict(**tag, grouping="all", segment="all", **diagnostics(data)))
        for grouping in ("activity", "history"):
            for segment, part in data.groupby(grouping, observed=True):
                rows.append(dict(**tag, grouping=grouping, segment=segment, **diagnostics(part)))
    for period, columns in losses.items():
        table = pd.DataFrame(columns)
        if table.isna().any().any():
            raise ValueError("Unpaired squared errors")
        table.index = table.index.get_level_values("reported_date")
        intervals.append(paired_blocks(table, "offset_shared_90").assign(period=period))
    pd.concat(intervals).to_csv(dest / "paired_rmse.csv", index_label="method")
    pd.DataFrame(rows).to_csv(dest / "segments.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharey=True)
    test = result[result.period == "test"]
    for ax, metric in zip(axes, ["rmse", "busy_rmse"]):
        for w, color, shift in zip(WINDOWS, ["#00796b", "#ac481a"], [-.11, .11]):
            part = test[test.window == w]
            ax.scatter(part[metric], np.arange(len(part)) + shift, label=f"{w} days", color=color)
            ax.set_yticks(np.arange(len(part)), part.model.str.replace("_", " "))
        ax.set_xlabel("RMSE in sessions" if metric == "rmse" else "RMSE on days with 4+ starts")
        ax.grid(axis="x", alpha=.25)
    axes[1].legend()
    fit = f"{args.training_days}-day fit" if args.training_days else "all published training"
    fig.suptitle(f"September replay · {args.scenario} / {args.target_policy} · {fit} · "
                 f"{test.n.iloc[0]:,} matched device-days")
    fig.tight_layout()
    fig.savefig(dest / "errors.png", dpi=150)


if __name__ == "__main__":
    main()
