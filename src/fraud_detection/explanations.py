"""Explain the linear total underlying a logistic fraud score."""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted


def logistic_contributions(model: Pipeline, payments: pd.DataFrame) -> pd.DataFrame:
    """Return weight times transformed value per payment and model feature.

    Add the fitted classifier's intercept to each row sum to reconstruct its
    decision function. Contributions are relative to zero in transformed space.
    """
    classifier = model["classifier"]
    if not isinstance(classifier, LogisticRegression):
        raise TypeError("Expected a logistic regression pipeline.")
    check_is_fitted(classifier)
    if not np.array_equal(classifier.classes_, [0, 1]):
        raise ValueError("Expected binary labels with fraud coded as 1.")

    values = model["features"].transform(payments)
    if not values.columns.equals(pd.Index(classifier.feature_names_in_)):
        raise ValueError("The transformed features must match the fitted classifier.")
    if not np.isfinite(values.to_numpy()).all():
        raise ValueError("Each transformed value must be finite.")
    return values.mul(classifier.coef_[0], axis="columns")
