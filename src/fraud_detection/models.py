"""Build unfitted models so that every fit learns from its own training rows."""

from typing import Literal

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from fraud_detection.features import make_preprocessor


def make_logistic_model(
    *,
    class_weight: Literal["balanced"] | None = None,
    log_amount: bool = True,
    zero_flag: bool = True,
) -> Pipeline:
    """Choose the training weights and amount features before fitting."""
    features = make_preprocessor(log_amount=log_amount, zero_flag=zero_flag)
    classifier = LogisticRegression(
        solver="lbfgs", max_iter=1000, tol=1e-8, class_weight=class_weight
    )
    return Pipeline([("features", features), ("classifier", classifier)])


def fraud_amount_weights(y_train: pd.Series, amounts: pd.Series) -> pd.Series:
    """Redistribute weight within training frauds, preserving each class total.

    Half of the fraud weight is shared equally and half in proportion to amount.
    Pass the result to the unbalanced pipeline as classifier__sample_weight.
    """
    if not y_train.index.is_unique or not y_train.index.equals(amounts.index):
        raise ValueError("Training labels and amounts need matching unique indices.")
    if not y_train.isin([0, 1]).all():
        raise ValueError("Expected 0 for legitimate payments and 1 for fraud.")
    if amounts.isna().any() or not np.isfinite(amounts).all() or (amounts < 0).any():
        raise ValueError("Training amounts must be finite and nonnegative.")

    fraud = y_train == 1
    mean_amount = amounts[fraud].mean()
    if pd.isna(mean_amount) or not np.isfinite(mean_amount) or mean_amount <= 0:
        raise ValueError("Need at least one fraud with a positive training amount.")
    weights = pd.Series(1.0, index=y_train.index)
    weights.loc[fraud] = 0.5 + 0.5 * amounts[fraud] / mean_amount
    return weights


def make_forest_model(*, n_estimators: int = 100) -> Pipeline:
    """Keep the logistic model's input features and fit an unweighted forest."""
    classifier = RandomForestClassifier(
        n_estimators=n_estimators,
        max_features="sqrt",
        min_samples_leaf=2,
        random_state=42,
        n_jobs=1,  # Accumulate tree scores in a reproducible order.
    )
    return Pipeline([("features", make_preprocessor()), ("classifier", classifier)])
