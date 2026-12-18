"""Run all methods in the same audited context and verify saved predictions."""
import json
import warnings
import uuid
import platform
import numpy as np
from pathlib import Path

import lightgbm as lgb
import pandas as pd
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer
from threadpoolctl import threadpool_limits

from scripts.restore_v21_sources import restore
from src.models.v21 import baselines, lightgbm, poisson, ridge
from src.models.v21.benchmark import PERIODS, ROOT, WINDOWS, arguments, fit_period, load_context, prepare, sha256, source_hash
from src.models.v21.p0 import compare


# Preserve the three configurations evaluated for the corrected comparison.
RELEASE_GRID = [dict(num_leaves=leaves, min_child_samples=minimum, learning_rate=rate,
             n_estimators=trees)
        for leaves, minimum, rate, trees in [(7, 200, .05, 120), (15, 100, .05, 160),
                                              (31, 50, .03, 240)]]


def categorical_ridge(params):
    return make_pipeline(FunctionTransformer(poisson.weekday_features), ridge.make_estimator(params))


def methods():
    alpha = [{"alpha": a} for a in ridge.ALPHAS]
    specs = {
        name: (None, [{"method": name}], baselines.historical_prediction)
        for name in baselines.METHODS}
    for local in (False, True):
        name = "offset_local" if local else "offset_shared"
        grid = [dict(local=local, strength=s) for s in (1, 7, 28)]
        specs[name] = (None, grid, poisson.offset_prediction)
    specs.update(
        ridge=(ridge.make_estimator, alpha, None),
        ridge_weekday=(categorical_ridge, alpha + [{"alpha": 1000.}], None),
        poisson_no_weekday=(poisson.make_estimator,
                            [dict(p, weekday=False) for p in poisson.GRID], None),
        poisson=(poisson.make_estimator, poisson.GRID, None),
        lightgbm=(lightgbm.make_estimator, RELEASE_GRID, None))
    return specs


def main():
    args = arguments(training_option=True)
    args.output = Path(args.output)
    if args.training_days:
        args.output /= f"fit_{args.training_days}d"
    if restore(ROOT, [], apply=False):
        raise ValueError("Original audited sources required")
    warnings.simplefilter("error", ConvergenceWarning)
    run_id = uuid.uuid4().hex
    source = source_hash()
    loader, frames, shared, freeze, commit = load_context(args)
    specs = methods()
    chosen = {}
    for period, (origin, end) in PERIODS.items():
        for w in WINDOWS:
            frame, manifest = frames[w]
            prepared = prepare(loader, frame, manifest, period, args.target_policy, args.training_days)
            for name, (factory, grid, raw) in specs.items():
                if period == "test":
                    grid = [chosen[name, w]]
                inputs = prepared
                if name == "lightgbm":
                    pre = prepared["preprocessor"]
                    inputs = dict(prepared, X_train=pre.transform(prepared["training"], name),
                                  X_predict=pre.transform(prepared["candidates"], name))
                with threadpool_limits(limits=2, user_api="blas"):
                    params, out, summary = fit_period(
                        loader, frame, manifest, period, name, args.scenario, w, args.target_policy,
                        factory, grid, shared[period], raw, prepared=inputs, training_days=args.training_days)
                chosen[name, w] = params
                dest = args.output / name / args.scenario / args.target_policy / f"{w}d"
                dest.mkdir(parents=True, exist_ok=True)
                if source != summary["source_sha256"]:
                    raise RuntimeError("Training source changed during run")
                summary.update(run_id=run_id, python_version=platform.python_version(),
                               numpy_version=np.__version__, pandas_version=pd.__version__,
                               selected_params=params, training_days=args.training_days,
                               freeze_sha256=freeze, git_commit=commit,
                               sklearn_version=sklearn.__version__, lightgbm_version=lgb.__version__,
                               scenario=args.scenario, target_policy=args.target_policy, window=w)
                out.to_csv(dest / f"{period}_predictions.csv.gz", index=False,
                           compression={"method": "gzip", "mtime": 0, "compresslevel": 1})
                summary["prediction_sha256"] = sha256(dest / f"{period}_predictions.csv.gz")
                (dest / f"{period}_metrics.json").write_text(json.dumps(summary, indent=2))
            del inputs, prepared
    compare(args, freeze, commit, specs, "metrics.csv")


if __name__ == "__main__":
    main()
