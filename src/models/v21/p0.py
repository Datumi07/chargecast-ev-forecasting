"""Run Ridge and historical baselines on one frozen benchmark context."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.restore_v21_sources import restore
from src.models.v21.baselines import METHODS, run_baselines
from src.models.v21.benchmark import (
    KEYS, PERIODS, ROOT, WINDOWS, arguments, key_frame, load_context, metrics, run, sha256, source_hash,
)
from src.models.v21.ridge import ALPHAS, make_estimator

MODELS = ("ridge", *METHODS)


def matched_predictions(path):
    data = key_frame(pd.read_csv(path, dtype={"com_id": "string"}))
    if not pd.api.types.is_bool_dtype(data["matched"]) or data["matched"].isna().any():
        raise ValueError(f"Invalid matched flag: {path}")
    return data.loc[data.matched].sort_values(KEYS).reset_index(drop=True)


def compare(args, freeze_hash, commit, models=MODELS, filename="p0_metrics.csv"):
    root = Path(args.output)
    rows = []
    delayed = []
    runs = set()
    locked = {}
    source = source_hash()
    for period, (origin, _) in PERIODS.items():
        reference = None
        populations = {}
        for model in models:
            for w in WINDOWS:
                folder = root / model / args.scenario / args.target_policy / f"{w}d"
                path = folder / f"{period}_predictions.csv.gz"
                data = key_frame(pd.read_csv(path, dtype={"com_id": "string"})).sort_values(KEYS).reset_index(drop=True)
                for flag in ("matched", "delayed"):
                    if data[flag].dtype != bool:
                        raise ValueError("Invalid evaluation flag")
                if (data.matched & data.delayed).any() or (period == "test" and data.delayed.any()):
                    raise ValueError("Overlapping evaluation sets")
                population = data[KEYS + ["y_true", "matched", "delayed"]]
                if not populations.setdefault(w, population).equals(population):
                    raise ValueError("Forecast populations differ")
                out = data[data.matched].reset_index(drop=True)
                summary = json.loads((folder / f"{period}_metrics.json").read_text(encoding="utf-8"))
                provenance = {"freeze_sha256": freeze_hash, "git_commit": commit,
                              "scenario": args.scenario, "target_policy": args.target_policy,
                              "window": w, "training_days": getattr(args, "training_days", None),
                              "source_sha256": source, "prediction_sha256": sha256(path)}
                runs.add(summary.get("run_id"))
                if len(runs) != 1 or (filename != "p0_metrics.csv" and None in runs):
                    raise ValueError("Partial or mixed runs")
                if period == "validation":
                    locked[model, w] = min(summary["trials"], key=lambda t: t["rmse"])["params"]
                if locked[model, w] != summary["selected_params"]:
                    raise ValueError("Selection mismatch")
                if data.delayed.any():
                    late = data[data.delayed]
                    delayed.append(dict(model=model, window=w, **metrics(late.y_true, late.y_pred)))
                if any(summary.get(k) != v for k, v in provenance.items()):
                    raise ValueError(f"Stale or incompatible results: {folder}")
                for col, value in {"model": model, "scenario": args.scenario,
                                   "target_policy": args.target_policy, "window": w,
                                   "fit_origin": origin}.items():
                    if not out[col].eq(value).all():
                        raise ValueError(f"Unexpected {col}: {folder}")
                if reference is None:
                    reference = out[KEYS + ["y_true"]].copy()
                elif not out[KEYS].equals(reference[KEYS]) or not np.array_equal(
                    out.y_true.to_numpy(), reference.y_true.to_numpy()
                ):
                    raise ValueError(f"Matched keys or actuals differ: {folder}")
                score = metrics(out.y_true, out.y_pred)
                for name, value in score.items():
                    stored = summary["matched"][name]
                    if value is None or stored is None:
                        if value != stored:
                            raise ValueError(f"Metric mismatch: {folder}: {name}")
                    elif not np.isclose(value, stored, rtol=1e-9, atol=1e-12):
                        raise ValueError(f"Metric mismatch: {folder}: {name}")
                rows.append({"period": period, "model": model, "window": w,
                             "scenario": args.scenario, "target_policy": args.target_policy,
                             **score, **summary["coverage"],
                             "direct_coverage_matched": summary.get("direct_coverage_matched"),
                             "freeze_sha256": freeze_hash, "git_commit": commit})
    result = pd.DataFrame(rows)
    for method in METHODS:
        if method not in models:
            continue
        ref = result.loc[result.model.eq(method), ["period", "window", "rmse"]]
        ref = ref.rename(columns={"rmse": "reference_rmse"})
        result = result.merge(ref, on=["period", "window"], how="left", validate="many_to_one")
        denominator = result.pop("reference_rmse").replace(0, np.nan)
        result[f"rmse_improvement_vs_{method}_pct"] = 100 * (denominator - result.rmse) / denominator
    dest = root / "comparison" / args.scenario / args.target_policy
    dest.mkdir(parents=True, exist_ok=True)
    if delayed:
        pd.DataFrame(delayed).to_csv(dest / ("delayed_" + filename), index=False)
    result.to_csv(dest / filename, index=False)
    print(result[["period", "model", "window", "n", "mae", "rmse"]].to_string(index=False))
    print(f"Matched comparison: {dest / filename}")
    return result


def main():
    args = arguments()
    args.output = Path(args.output) / "p0"
    if restore(ROOT, [], apply=False) != 0:
        raise SystemExit("Restore audited loader and original tests before running P0")
    context = load_context(args)
    run("ridge", make_estimator, [{"alpha": a} for a in ALPHAS], args, context=context)
    run_baselines(args, context=context)
    compare(args, context[3], context[4])


if __name__ == "__main__":
    main()
