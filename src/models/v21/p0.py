"""Run Ridge and historical baselines on one frozen benchmark context."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.restore_v21_sources import restore
from src.models.v21.baselines import METHODS, run_baselines
from src.models.v21.benchmark import (
    KEYS, PERIODS, ROOT, WINDOWS, arguments, key_frame, load_context, metrics, run,
)
from src.models.v21.ridge import ALPHAS, make_estimator

MODELS = ("ridge", *METHODS)


def matched_predictions(path):
    data = key_frame(pd.read_csv(path, dtype={"com_id": "string"}))
    if not pd.api.types.is_bool_dtype(data["matched"]) or data["matched"].isna().any():
        raise ValueError(f"Invalid matched flag: {path}")
    return data.loc[data.matched].sort_values(KEYS).reset_index(drop=True)


def compare(args, freeze_hash, commit):
    root = Path(args.output)
    rows = []
    for period, (origin, _) in PERIODS.items():
        reference = None
        for model in MODELS:
            for w in WINDOWS:
                folder = root / model / args.scenario / args.target_policy / f"{w}d"
                out = matched_predictions(folder / f"{period}_predictions.csv.gz")
                summary = json.loads((folder / f"{period}_metrics.json").read_text(encoding="utf-8"))
                provenance = {"freeze_sha256": freeze_hash, "git_commit": commit,
                              "scenario": args.scenario, "target_policy": args.target_policy,
                              "window": w}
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
        ref = result.loc[result.model.eq(method), ["period", "window", "rmse"]]
        ref = ref.rename(columns={"rmse": "reference_rmse"})
        result = result.merge(ref, on=["period", "window"], how="left", validate="many_to_one")
        denominator = result.pop("reference_rmse").replace(0, np.nan)
        result[f"rmse_improvement_vs_{method}_pct"] = 100 * (denominator - result.rmse) / denominator
    dest = root / "comparison" / args.scenario / args.target_policy
    dest.mkdir(parents=True, exist_ok=True)
    result.to_csv(dest / "p0_metrics.csv", index=False)
    print(result[["period", "model", "window", "n", "mae", "rmse"]].to_string(index=False))
    print(f"Matched comparison: {dest / 'p0_metrics.csv'}")
    return result


def main():
    args = arguments()
    if restore(ROOT, [], apply=False) != 0:
        raise SystemExit("Restore audited loader and original tests before running P0")
    context = load_context(args)
    run("ridge", make_estimator, [{"alpha": a} for a in ALPHAS], args, context=context)
    run_baselines(args, context=context)
    compare(args, context[3], context[4])


if __name__ == "__main__":
    main()
