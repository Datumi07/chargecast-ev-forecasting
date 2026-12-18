"""Fixed-origin Poisson regression and publication-safe V1 controls."""
import numpy as np
import pandas as pd
from sklearn.linear_model import PoissonRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from src.models.v21.benchmark import arguments, run

GRID = [{"alpha": a} for a in (0.01, 0.1, 1.0, 10.0)]


def weekday_features(x):
    if not x.weekday.isin(range(7)).all():
        raise ValueError("Expected weekdays 0 through 6")
    days = pd.Categorical(x.weekday, categories=range(7))
    return pd.get_dummies(x.assign(weekday=days), columns=["weekday"], dtype=float)


def log_features(x, weekday=True):
    # Keep missing flags binary and compress high counts before the log link.
    x = x.copy()
    for col in x:
        if col.startswith(("mean_sessions_", "lag_", "demand_std_", "days_since_",
                           "fault_", "communication_", "faults_", "uptime_age_")) and not col.endswith("missing"):
            x[col] = np.log1p(x[col])
    return weekday_features(x) if weekday else x.drop(columns="weekday")


def make_estimator(params):
    return make_pipeline(
        FunctionTransformer(log_features, kw_args={"weekday": params.get("weekday", True)}),
        StandardScaler(),
        PoissonRegressor(alpha=params["alpha"], solver="newton-cholesky", max_iter=100))


def weekly_level(rows):
    n = rows.valid_days_7
    # Frozen means require two days. A single zero is identifiable from the ratio.
    mean = rows.mean_sessions_7.mask((n == 1) & (rows.zero_day_ratio_7 == 1), 0)
    for lag in (rows.lag_1, rows.lag_7):
        mean = mean.mask((n == 1) & lag.notna(), lag)
    if mean[n >= 2].isna().any():
        raise ValueError("Missing weekly mean with sufficient history")
    return ((mean * n + 1) / (n + 1)).fillna(1)


def offset_prediction(train, candidates, frame, manifest, params):
    strength = params["strength"]
    keys = ["weekday"]
    if params["local"]:
        keys.append("com_id")
    totals = train.assign(level=weekly_level(train)).groupby(keys)[["y_selected", "level"]].sum()
    factor = (totals.y_selected + strength) / (totals.level + strength)
    effect = candidates[keys].join(factor.rename("factor"), on=keys).factor
    pred = weekly_level(candidates) * effect.fillna(1)
    return pred, np.where(effect.isna(), "prior_only", "direct")


if __name__ == "__main__":
    run("poisson", make_estimator, GRID, arguments())
