"""Verify local explanations on invented payments with no dataset required."""

import numpy as np
import pandas as pd
import pytest
from sklearn.exceptions import NotFittedError

from fraud_detection.explanations import logistic_contributions
from fraud_detection.features import INPUT_COLUMNS
from fraud_detection.models import make_forest_model, make_logistic_model


@pytest.fixture
def payments():
    rows = pd.DataFrame(0.0, index=[40, 22, 5, 3, 11, 8], columns=INPUT_COLUMNS)
    rows["Amount"] = [0, 10, 50, 120, 99, 0]
    rows["V17"] = [-2, -1, 1, 2, 0, 1]
    return rows


@pytest.mark.parametrize("balance", [None, "balanced"])
@pytest.mark.parametrize("log_amount", [False, True])
@pytest.mark.parametrize("zero_flag", [False, True])
def test_contributions_reconstruct_the_linear_total_and_score(
    payments, balance, log_amount, zero_flag
):
    model = make_logistic_model(
        class_weight=balance, log_amount=log_amount, zero_flag=zero_flag
    ).fit(payments, [1, 1, 0, 0, 0, 0])
    later = payments.iloc[[4, 0]].copy()
    later["V17"] = [2.0, -2.0]
    terms = logistic_contributions(model, later)
    features = model["features"].transform(later)
    classifier = model["classifier"]
    assert terms.index.equals(later.index)
    assert terms.columns.equals(features.columns)
    assert terms["V17"].iloc[0] < 0 < terms["V17"].iloc[1]
    if zero_flag:
        np.testing.assert_allclose(terms["IsZeroAmount"], [0, classifier.coef_[0, -1]])
    np.testing.assert_allclose(terms, features.to_numpy() * classifier.coef_[0])

    linear = classifier.intercept_[0] + terms.sum(axis=1)
    np.testing.assert_allclose(linear, model.decision_function(later))
    np.testing.assert_allclose(
        1 / (1 + np.exp(-linear)), model.predict_proba(later)[:, 1]
    )

    # Replaying one row and revealing the label must leave its explanation intact.
    single = later.iloc[:1].assign(Time=90000, Class=1)
    pd.testing.assert_frame_equal(logistic_contributions(model, single), terms.iloc[:1])


def test_only_fitted_binary_fraud_logistic_models_are_supported(payments):
    with pytest.raises(NotFittedError):
        logistic_contributions(make_logistic_model(), payments)
    with pytest.raises(TypeError, match="logistic"):
        logistic_contributions(make_forest_model(), payments)
    wrong_labels = make_logistic_model().fit(payments, [-1, -1, 1, 1, 1, 1])
    with pytest.raises(ValueError, match="binary"):
        logistic_contributions(wrong_labels, payments)


def test_missing_feature_value_cannot_silently_disappear_from_the_sum(payments):
    model = make_logistic_model().fit(payments, [1, 1, 0, 0, 0, 0])
    with pytest.raises(ValueError, match="finite"):
        logistic_contributions(model, payments.assign(V17=np.nan))
