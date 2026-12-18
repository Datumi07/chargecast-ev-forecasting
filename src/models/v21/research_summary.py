"""Build decision and research-question tables from the published V2.1 aggregates.

No training or row-level scoring takes place here. Use verify_release for
the independent frozen-label and prediction verification before publication.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_RELEASE = ROOT / "reports/benchmark_v21/released"
WINDOWS = (30, 90)
PERIODS = ("validation", "test")
MODELS = ("lag7", "mean7", "offset_shared", "offset_local", "ridge",
          "ridge_weekday", "poisson_no_weekday", "poisson", "lightgbm")
PRIMARY = ("ridge_weekday", "poisson", "lightgbm")
NAMES = {"lag7": "Lag-7", "mean7": "Mean-7", "offset_shared": "Shared offset",
         "offset_local": "Local offset", "ridge": "Ridge",
         "ridge_weekday": "Categorical Ridge", "poisson_no_weekday": "Poisson without weekday",
         "poisson": "Shared Poisson", "lightgbm": "LightGBM"}
SCORES = ["n", "rmse", "mae", "bias", "busy_n", "busy_rmse", "busy_underprediction_rate"]
RUNS = {"all": ("daily_feed", "baseline", "all", ""),
        "30d": ("daily_feed", "baseline", "30", "fit_30d"),
        "90d": ("daily_feed", "baseline", "90", "fit_90d"),
        "monthly": ("monthly_report", "baseline", "all", ""),
        "conservative": ("daily_feed", "conservative", "all", "")}
KEY = ["period", "model", "window"]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def metric_index(frame, keys):
    require(not frame[keys].isna().any().any() and not frame.duplicated(keys).any(),
            f"Missing or duplicate aggregate keys: {keys}")
    return frame.set_index(keys).sort_index()


def scores_equal(a, b, label):
    require(a.index.equals(b.index), f"Population keys differ: {label}")
    require(np.allclose(a[SCORES], b[SCORES], rtol=1e-9, atol=1e-12, equal_nan=True),
            f"Metric or count mismatch: {label}")


def validate_scores(frame, label):
    require(np.isfinite(frame[SCORES]).all().all(), f"Nonfinite score: {label}")
    for col in ("n", "busy_n"):
        require(frame[col].eq(frame[col].astype(int)).all(), f"Noninteger population: {label}")
    require((frame.n > 0).all() and (frame.busy_n > 0).all() and
            (frame.busy_n <= frame.n).all(), f"Invalid population: {label}")
    require((frame[["rmse", "mae", "busy_rmse"]] >= 0).all().all() and
            frame.busy_underprediction_rate.between(0, 1).all(), f"Invalid errors: {label}")


def validate_metrics(frame, label):
    expected = pd.MultiIndex.from_product([PERIODS, MODELS, WINDOWS], names=KEY)
    indexed = metric_index(frame, KEY)
    require(set(indexed.index) == set(expected), f"Incomplete experiment: {label}")
    validate_scores(frame, label)
    for period, part in frame.groupby("period"):
        require(part.n.nunique() == part.busy_n.nunique() == 1,
                f"Unmatched population: {label}/{period}")
        for window, group in part.groupby("window"):
            coverage = ["forecast_candidate", "forecast_eligible", "predictions",
                        "scored_eligible", "scored_matched", "candidate_without_prediction"]
            require(group[coverage].nunique().eq(1).all(), f"Inconsistent coverage: {label}/{window}")
            require(group.n.eq(group.scored_matched).all() and
                    group.predictions.eq(group.forecast_eligible).all() and
                    group.forecast_candidate.eq(group.predictions + group.candidate_without_prediction).all() and
                    (group.n <= group.scored_eligible).all() and
                    (group.scored_eligible <= group.predictions).all() and
                    (group.predictions <= group.forecast_candidate).all(), f"Invalid coverage: {label}")
    require(frame.freeze_sha256.nunique() == frame.git_commit.nunique() == 1,
            f"Mixed provenance: {label}")
    require(frame.freeze_sha256.str.fullmatch("[0-9a-f]{64}").all() and
            frame.git_commit.str.fullmatch("[0-9a-f]{40}").all(), f"Invalid provenance: {label}")
    return indexed


def read_release(root):
    root = Path(root)
    runs = {}
    population = pd.read_csv(root / "comparison/verified_populations.csv", dtype={"training": str})
    population = metric_index(population, ["scenario", "policy", "period", "lookback", "training"])
    for name, (scenario, policy, duration, folder) in RUNS.items():
        path = root / folder / "comparison" / scenario / policy / "metrics.csv"
        frame = pd.read_csv(path)
        require(frame.scenario.eq(scenario).all() and frame.target_policy.eq(policy).all(),
                f"Wrong scenario or policy: {name}")
        runs[name] = validate_metrics(frame, name)
        for (period, window), group in frame.groupby(["period", "window"]):
            pop = population.loc[scenario, policy, period, window, duration]
            require(group.n.eq(pop.scored).all() and group.predictions.eq(pop.forecasts).all(),
                    f"Verified population mismatch: {name}/{period}/{window}")
    require(len({(f.freeze_sha256.iloc[0], f.git_commit.iloc[0]) for f in runs.values()}) == 1,
            "Experiments have different freeze or base commit")
    history = pd.read_csv(root / "comparison/training_history.csv").rename(columns={"lookback": "window"})
    for name in ("all", "30d", "90d"):
        rows = history[history.training.eq(name)]
        scores_equal(metric_index(rows, KEY), runs[name], f"training_history/{name}")
    common = pd.read_csv(root / "comparison/common_sensitivity.csv")
    require(set(common.run) == set(RUNS), "Missing sensitivity run")
    for name, group in common.groupby("run"):
        indexed = metric_index(group, KEY)
        require(indexed.index.equals(runs[name].index), f"Incomplete common sensitivity: {name}")
        validate_scores(group, name)
        require((indexed.n <= runs[name].n).all() and
                (indexed.busy_n <= runs[name].busy_n).all(), f"Intersection exceeds source: {name}")
    require(common.groupby("period")[["n", "busy_n"]].nunique().eq(1).all().all(),
            "Inconsistent common sensitivity populations")
    segments = pd.read_csv(root / "comparison/daily_feed/baseline/segments.csv")
    overall = metric_index(segments[segments.grouping.eq("all")], KEY)
    scores_equal(overall, runs["all"], "overall segments")
    strata = segments[segments.grouping.eq("history")]
    metric_index(strata, KEY + ["segment"])
    require(set(strata.segment) == {"2-7", "8-21", "22-30"}, "Missing history strata")
    counts = strata.groupby(KEY)[["n", "busy_n"]].sum()
    require(counts.equals(runs["all"][["n", "busy_n"]]), "History strata do not partition population")
    require(strata.groupby(["period", "segment"])[["n", "busy_n"]].nunique().eq(1).all().all(),
            "Unmatched history stratum")
    ablation = pd.read_csv(root / "comparison/ablation.csv")
    metric_index(ablation, ["window", "period", "omitted"])
    validate_scores(ablation, "ablation")
    require(ablation.groupby(["window", "period"])[["n", "busy_n", "alpha", "run_id"]]
            .nunique().eq(1).all().all(), "Inconsistent ablation population or settings")
    full = ablation[ablation.omitted.eq("none")].assign(model="poisson")
    scores_equal(metric_index(full, KEY), runs["all"].loc[pd.IndexSlice[:, "poisson", :], :],
                 "Poisson full ablation")
    return runs, common, segments, ablation


def decision_table(runs):
    rows = []
    for run in ("all", "monthly", "conservative"):
        frame = runs[run]
        validation, test = frame.loc["validation"], frame.loc["test"]
        rank = validation.rmse.rank(method="min").astype(int)
        # Select from validation only. Deterministic tie break: smaller window,
        # then model name. September scores never participate in the choice.
        order = validation.reset_index().sort_values(["rmse", "window", "model"])
        best = tuple(order.iloc[0][["model", "window"]])
        selected = order.drop_duplicates("model").set_index("model")["window"]
        for (model, window), v in validation.iterrows():
            t = test.loc[model, window]
            rows.append(dict(run=run, scenario=v.scenario, target_policy=v.target_policy,
                             model=model, window=window, validation_n=int(v.n),
                             validation_rmse=v.rmse, validation_rank=int(rank.loc[model, window]),
                             selected_window=bool(selected.loc[model] == window),
                             recommended=bool((model, window) == best),
                             test_n=int(t.n), test_rmse=t.rmse, test_mae=t.mae, test_bias=t.bias,
                             busy_n=int(t.busy_n), busy_rmse=t.busy_rmse,
                             busy_underprediction_rate=t.busy_underprediction_rate,
                             forecast_candidate=int(t.forecast_candidate), predictions=int(t.predictions),
                             coverage=t.predictions/t.forecast_candidate,
                             mean7_rmse_gain_pct=100*(1-t.rmse/test.loc["mean7", window].rmse),
                             freeze_sha256=t.freeze_sha256, git_commit=t.git_commit))
    return pd.DataFrame(rows).sort_values(["run", "validation_rank", "window", "model"])


def table(headers, rows):
    return "\n".join(["| " + " | ".join(headers) + " |",
                      "| " + " | ".join(["---"]*len(headers)) + " |",
                      *["| " + " | ".join(map(str, row)) + " |" for row in rows]])


def render(runs, common, segments, ablation, decisions):
    fmt = lambda value: f"{value:.4f}"
    pct = lambda value: f"{100*value:.2f}%"
    lines = ["# ChargeCast V2.1 — Research findings and model decision",
             "",
             "Derived from the published comparison tables, not a new fit or row-level audit. "
             "Selection uses only labels published by the September 1 fit origin. "
             "September is a retrospective test. Daily delivery and zero carry are simulated.",
             "",
             "## RQ1 — Can learned models beat historical baselines?",
             "",
             "Primary benchmark: daily feed, baseline labels, all published training. "
             "Each method's displayed window is chosen on validation RMSE, never September RMSE.",
             ""]
    primary = decisions[(decisions.run == "all") & decisions.selected_window &
                        decisions.model.isin(["lag7", "mean7", *PRIMARY])]
    lines.append(table(["Method", "Feature days", "Validation RMSE", "Test RMSE", "MAE",
                        "RMSE reduction vs same-window Mean-7"], [
        [NAMES[r.model], r.window, fmt(r.validation_rmse), fmt(r.test_rmse), fmt(r.test_mae),
         f"{r.mean7_rmse_gain_pct:.2f}%"] for r in primary.itertuples()]))
    top = decisions[decisions.recommended & decisions.run.eq("all")].iloc[0]
    lines += ["", f"Validation recommends **{NAMES[top.model]} ({top.window}-day features)**. "
              f"It scored RMSE {top.test_rmse:.4f} on {top.test_n:,} matched September device-days. "
              "This is not a prospective performance guarantee.",
              "", "## RQ2 — Does sharing help with limited history?", "",
              "Compare local and shared weekday factors with the same fixed weekly offset and shrinkage grid. "
              "Training duration (calendar days of published labels) is independent of feature lookback.",
              ""]
    pairs = []
    for w in WINDOWS:
        for run in ("30d", "90d", "all"):
            t = runs[run].loc["test"]
            v = runs[run].loc["validation"]
            local, shared = t.loc["offset_local", w], t.loc["offset_shared", w]
            pairs.append([w, RUNS[run][2], fmt(v.loc["offset_local", w].rmse),
                          fmt(v.loc["offset_shared", w].rmse), fmt(local.rmse), fmt(shared.rmse),
                          f"{100*(1-local.rmse/shared.rmse):.2f}%"])
    local_val_wins = sum(runs[run].loc[("validation", "offset_local", w), "rmse"] <
                         runs[run].loc[("validation", "offset_shared", w), "rmse"]
                         for w in WINDOWS for run in ("30d", "90d", "all"))
    local_test_wins = sum(runs[run].loc[("test", "offset_local", w), "rmse"] <
                          runs[run].loc[("test", "offset_shared", w), "rmse"]
                          for w in WINDOWS for run in ("30d", "90d", "all"))
    lines += [table(["Feature days", "Fit days", "Local val", "Shared val", "Local test",
                    "Shared test", "Local test reduction"], pairs), "",
              f"The local offset has lower RMSE in {local_val_wins}/{len(pairs)} validation and "
              f"{local_test_wins}/{len(pairs)} September comparisons. "
              "These offset controls isolate pooling more closely than comparing different learned representations. "
              "Shared regression versus device-specific offsets also changes features and functional form, "
              "so it does not establish a pooling-only advantage.", "",
              "### Limited training duration", ""]
    rows = []
    for model in PRIMARY:
        for w in WINDOWS:
            rows.append([NAMES[model], w, *[fmt(runs[run].loc[("test", model, w), "rmse"])
                                          for run in ("30d", "90d", "all")]])
    lines += [table(["Model", "Feature days", "30 training days", "90 training days", "All published"], rows),
              "", "### Sparse available history", "",
              "The strata use prior 30-day usable as-of session-history counts, not device age, and share common scored keys.",
              ""]
    strata = segments[(segments.period == "test") & (segments.window == 90) &
                      (segments.grouping == "history") & segments.model.isin([*PRIMARY, "offset_local", "offset_shared"])]
    strata = strata.assign(segment=pd.Categorical(strata.segment, ["2-7", "8-21", "22-30"], ordered=True))
    lines += [table(["Model", "Valid days", "Scored days", "Devices", "RMSE", "Busy days", "Busy RMSE"],
                    [[NAMES[r.model], r.segment, r.n, r.devices, fmt(r.rmse), r.busy_n, fmt(r.busy_rmse)]
                     for r in strata.sort_values(["segment", "model"]).itertuples()]),
              "", "Sparse cases are uncommon, with very few busy labels. No-history devices are excluded; "
              "do not claim genuine cold-start reliability or full-network coverage.",
              "", "## RQ3 — How do models behave on high-usage days?", "",
              "Busy means actual recorded starts >= 4. Underprediction is prediction below truth, "
              "not a missed-alert rate. The number of busy days underestimated is derived from the published "
              "rate and count, not a new threshold-classification evaluation.", ""]
    lines.append(table(["Method", "Feature days", "Busy RMSE", "Busy underprediction",
                        "Underestimated / busy", "Overall bias"],
                       [[NAMES[r.model], r.window, fmt(r.busy_rmse), pct(r.busy_underprediction_rate),
                         f"{round(r.busy_underprediction_rate*r.busy_n):,}/{r.busy_n:,}", fmt(r.test_bias)]
                        for r in primary.itertuples()]))
    lines += ["", "A low underprediction rate is not necessarily a good forecast: overprediction can "
              "reduce it. Inspect busy RMSE and bias together. Models estimate conditional mean demand, "
              "not upper capacity or a calibrated probability of being busy.",
              "", "## Sensitivity and capacity to forecast", "",
              "On each scenario's own validation population the following choices are locked; "
              "the common September intersection below is a separate diagnostic, not a tuning set.", ""]
    chosen = decisions[decisions.recommended]
    lines += [table(["Scenario", "Targets", "Selected model", "Feature days", "Selection RMSE",
                    "Test RMSE (own keys)", "Forecast coverage"],
                   [[r.scenario, r.target_policy, NAMES[r.model], r.window, fmt(r.validation_rmse),
                     fmt(r.test_rmse), f"{r.predictions:,}/{r.forecast_candidate:,} ({pct(r.coverage)})"]
                    for r in chosen.itertuples()]), ""]
    subset = common.query("period == 'test' and window == 90 and model in @PRIMARY")
    pivot = subset.pivot(index="model", columns="run", values="rmse")
    n = int(subset.n.iloc[0])
    lines += [f"Common September intersection: {n:,} device-days for all five experiments. "
              "These 90-day feature comparisons hold keys and labels constant.", "",
              table(["Model", "Daily baseline", "Daily conservative", "Monthly baseline"],
                    [[NAMES[m], fmt(pivot.loc[m, "all"]), fmt(pivot.loc[m, "conservative"]),
                      fmt(pivot.loc[m, "monthly"])] for m in PRIMARY]), "",
              "Differences reflect assumptions about delivery and retained labels, not observed live performance. "
              "The monthly ranking can change; do not choose settings after viewing September.",
              "", "## Poisson feature diagnostics", ""]
    a = ablation.query("window == 90 and period == 'test'").sort_values("omitted")
    base = float(a.loc[a.omitted.eq("none"), "rmse"].iloc[0])
    lines += [table(["Removed group", "Test RMSE", "Change vs full"],
                    [[r.omitted, fmt(r.rmse), f"{r.rmse-base:+.4f}"] for r in a.itertuples()]), "",
              "Keep the full validation-selected specification. Test ablation is descriptive; "
              "it does not justify selecting a smaller model using test outcomes.", "",
              "## Release limits and next steps", "",
              "- Row-level forecasts are local. This summary checks consistency of released aggregate tables only; "
              "run verify_release against the frozen features and forecast files for row-level evidence.",
              "- Existing source-hash discrepancies, inferred-zero assumptions and missing receipt logs remain limitations.",
              "- Hurdle and dashboard integration are separate work; do not imply that operational deployment is validated.",
              "- AI-assisted research summary and consistency checks require team review and course-policy acknowledgement.",
              ""]
    return "\n".join(lines)


def build(root):
    runs, common, segments, ablation = read_release(root)
    decisions = decision_table(runs)
    return {"decision_table.csv": decisions.to_csv(index=False, float_format="%.10g", lineterminator="\n"),
            "research_findings.md": render(runs, common, segments, ablation, decisions)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, default=DEFAULT_RELEASE)
    parser.add_argument("--check", action="store_true", help="Fail if the released summary is stale")
    args = parser.parse_args()
    output = args.release / "analysis"
    results = build(args.release)
    if not args.check:
        output.mkdir(parents=True, exist_ok=True)
    for name, content in results.items():
        path = output / name
        if args.check:
            require(path.is_file() and path.read_text(encoding="utf-8") == content,
                    f"Stale research summary: {path}")
        else:
            path.write_text(content, encoding="utf-8", newline="\n")
    print(f"Aggregate research summary {'verified' if args.check else 'generated'}: {output}")


if __name__ == "__main__":
    main()
