"""Shared LightGBM for the frozen V2.1 benchmark (LightGBM 4.7.0)."""
from lightgbm import LGBMRegressor

from src.models.v21.benchmark import arguments, run

# Fixed before evaluation. The shared runner chooses by validation RMSE per window.
GRID = [
    dict(num_leaves=15, learning_rate=0.05, n_estimators=200, min_child_samples=100),
    dict(num_leaves=31, learning_rate=0.05, n_estimators=200, min_child_samples=100),
    dict(num_leaves=15, learning_rate=0.1, n_estimators=200, min_child_samples=30),
    dict(num_leaves=31, learning_rate=0.05, n_estimators=500, min_child_samples=30),
]


def make_estimator(params):
    # Missing indicators come from prepare_origin. Preserve native NaNs.
    return LGBMRegressor(objective="regression", random_state=42, n_jobs=4,
                         verbosity=-1, deterministic=True, force_col_wise=True, **params)


if __name__ == "__main__":
    run("lightgbm", make_estimator, GRID, arguments())
