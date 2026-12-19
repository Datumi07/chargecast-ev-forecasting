"""Matched two-part session forecasts on the frozen V2.1 panel."""
import uuid
import warnings
from pathlib import Path

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_X_y, check_array, check_is_fitted
from threadpoolctl import threadpool_limits

from src.models.v21 import benchmark, ridge
from src.models.v21.p0 import compare


class HurdleRidge(RegressorMixin, BaseEstimator):
    """Estimate P(Y > 0 | X) and E[Y | Y > 0, X] separately."""

    def __init__(self, alpha=1.0, C=1.0, max_iter=1000):
        self.alpha = alpha
        self.C = C
        self.max_iter = max_iter

    def fit(self, X, y):
        X, y = check_X_y(X, y, dtype=float, y_numeric=True)
        if (y < 0).any() or (y != np.floor(y)).any():
            raise ValueError("Expected nonnegative session counts")
        positive = y > 0
        self.n_features_in_ = X.shape[1]
        self.positive_rate_ = float(positive.mean())
        self.gate_ = self.amount_ = None
        if 0 < self.positive_rate_ < 1:
            self.gate_ = make_pipeline(
                StandardScaler(), LogisticRegression(C=self.C, max_iter=self.max_iter)
            ).fit(X, positive)
        if positive.any():
            self.amount_ = ridge.make_estimator({"alpha": self.alpha})
            self.amount_.fit(X[positive], y[positive])
        return self

    def predict(self, X):
        check_is_fitted(self, "positive_rate_")
        X = check_array(X, dtype=float)
        if X.shape[1] != self.n_features_in_:
            raise ValueError("Feature count differs from training")
        if self.amount_ is None:
            return np.zeros(len(X))
        probability = (self.gate_.predict_proba(X)[:, 1] if self.gate_ is not None
                       else self.positive_rate_)
        # A positive day has at least one session. The expectation can be below one.
        return probability * np.maximum(1.0, self.amount_.predict(X))


def make_estimator(params):
    return HurdleRidge(**params)


def main():
    args = benchmark.arguments()
    args.output = Path(args.output) / "hurdle_comparison"
    context = benchmark.load_context(args)
    run_id = uuid.uuid4().hex
    grid = [{"alpha": a} for a in ridge.ALPHAS]
    with warnings.catch_warnings(), threadpool_limits(limits=2, user_api="blas"):
        warnings.simplefilter("error", ConvergenceWarning)
        for name, factory in (("ridge", ridge.make_estimator), ("hurdle", make_estimator)):
            benchmark.run(name, factory, grid, args, context=context, run_id=run_id)
    compare(args, context[3], context[4], ("ridge", "hurdle"), "metrics.csv")


if __name__ == "__main__":
    main()
