"""Post-selection diagnostics. Hold the full Poisson penalty fixed within a lookback."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src import model_data_v21 as loader
from src.models.v21 import poisson
from src.models.v21.benchmark import PERIODS, WINDOWS, arguments, check_freeze, metrics, sha256, source_hash
from src.models.v21.p0 import matched_predictions


def group(column, manifest):
    base = column.removesuffix("__missing")
    if base.startswith("lag_"):
        return "lags"
    if base in manifest["fixed_context"]:
        return "lifecycle"
    if base in ("month", "weekday"):
        return base
    if base.endswith(("_7", "_30", "_90")):
        return "rolling" + base.split("_")[-1]
    return "aux"


def main():
    args = arguments()
    if args.scenario != "daily_feed" or args.target_policy != "baseline":
        raise ValueError("Ablations require the primary run")
    root = Path(args.output)
    freeze = check_freeze(Path(args.data), args.scenario)
    rows = []
    runs = set()
    for w in WINDOWS:
        f, manifest = loader.load_features(args.data, args.scenario, w)
        base = root / "poisson/daily_feed/baseline" / f"{w}d"
        alpha = json.loads((base/"validation_metrics.json").read_text())["selected_params"]["alpha"]
        for period, (origin, end) in PERIODS.items():
            meta = json.loads((base/f"{period}_metrics.json").read_text())
            path = base/f"{period}_predictions.csv.gz"
            runs.add(meta["run_id"])
            if (len(runs) != 1 or meta["freeze_sha256"] != freeze or meta["source_sha256"] != source_hash()
                    or meta["prediction_sha256"] != sha256(path) or meta["selected_params"]["alpha"] != alpha
                    or meta["training_days"] is not None):
                raise ValueError("Incompatible primary run")
            ref = matched_predictions(path)
            a = loader.prepare_origin(f, manifest, origin, pd.date_range(origin, end), model="poisson")
            cand = a["candidates"]
            index = pd.MultiIndex.from_frame(cand[loader.KEY]).get_indexer(pd.MultiIndex.from_frame(ref[loader.KEY]))
            if index.min() < 0 or (period == "validation" and
                    not cand.label_ready_at.iloc[index].le(PERIODS["test"][0]).all()):
                raise ValueError("Unavailable or unmatched labels")
            np.testing.assert_array_equal(cand.sessions_target.to_numpy()[index], ref.y_true)
            x = a["X_train"]
            groups = {c: group(c, manifest) for c in x}
            for omit in ["none", *sorted(set(groups.values()))]:
                cols = [c for c in x if groups[c] != omit or c == "weekday"]
                model = poisson.make_estimator(dict(alpha=alpha, weekday=omit != "weekday"))
                with threadpool_limits(limits=2):
                    model.fit(x[cols], a["training"].y_selected)
                    pred = model.predict(a["X_predict"][cols].iloc[index])
                if omit == "none":
                    np.testing.assert_allclose(pred, ref.y_pred, atol=1e-8)
                rows.append(dict(window=w, period=period, omitted=omit, alpha=alpha,
                                 run_id=meta["run_id"], **metrics(ref.y_true, pred)))
            del a, x, cand
        del f
    pd.DataFrame(rows).to_csv(root / "comparison/ablation.csv", index=False)


if __name__ == "__main__":
    main()
