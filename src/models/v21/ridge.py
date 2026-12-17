"""Shared Ridge regression, fixed fit origins and validation-only alpha selection."""
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.models.v21.benchmark import arguments, run

ALPHAS = (0.1, 1.0, 10.0, 100.0)


def make_estimator(params):
    # The frozen loader handles missing numeric values and indicators.
    # Scale after imputation, fit only on the training rows.
    return make_pipeline(StandardScaler(), Ridge(alpha=params["alpha"]))


if __name__ == "__main__":
    run("ridge", make_estimator, [{"alpha": a} for a in ALPHAS], arguments())
