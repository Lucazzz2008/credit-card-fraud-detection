"""Build unfitted models so that every fit learns from its own training rows."""

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from fraud_detection.features import make_preprocessor


def make_logistic_model() -> Pipeline:
    """Use the log amount, zero flag and 28 components with unweighted labels."""
    return Pipeline(
        [
            ("features", make_preprocessor()),
            ("classifier", LogisticRegression(solver="lbfgs", max_iter=1000, tol=1e-8)),
        ]
    )
