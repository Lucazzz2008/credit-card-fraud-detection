"""Exercise the whole scoring path with invented payments only."""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from fraud_detection.features import INPUT_COLUMNS, make_preprocessor
from fraud_detection.models import make_logistic_model


def test_score_matches_weighted_sum_and_sigmoid():
    train = pd.DataFrame(0.0, index=range(8), columns=INPUT_COLUMNS)
    train["V1"] = [-2, 1, -1, 1, 2, 1, 0, -1]
    train["Amount"] = [0, 30, 99, 0, 70, 10, 100, 12]
    model = make_logistic_model().fit(train, [1, 0, 1, 0, 0, 1, 0, 1])

    # Test two new payments with and without the zero-amount indicator.
    later = pd.DataFrame(0.0, index=[8, 9], columns=INPUT_COLUMNS)
    later["Amount"] = [0, 500]
    values = model["features"].transform(later)
    assert list(values) == INPUT_COLUMNS[:-1] + ["LogAmount", "IsZeroAmount"]
    classifier = model["classifier"]
    assert classifier.n_iter_[0] < classifier.max_iter
    assert model.classes_.tolist() == [0, 1]
    linear = values.to_numpy() @ classifier.coef_[0] + classifier.intercept_[0]
    expected = 1 / (1 + np.exp(-linear))
    scores = model.predict_proba(later)[:, 1]
    np.testing.assert_allclose(scores, expected)

    # Replay should work without a label and ignore any extra fields.
    single = model.predict_proba(later.iloc[[1]])[0, 1]
    np.testing.assert_allclose(single, scores[1])
    with_extras = later.assign(Class=[1, 0], Time=[90000, 92000])
    np.testing.assert_allclose(model.predict_proba(with_extras)[:, 1], scores)


@pytest.mark.parametrize("log_amount", [False, True])
@pytest.mark.parametrize("zero_flag", [False, True])
def test_feature_switches_preserve_the_same_balanced_classifier(log_amount, zero_flag):
    rows = pd.DataFrame(0.0, index=range(10), columns=INPUT_COLUMNS)
    rows["Amount"] = [0, 1, 2, 3, 50, 0, 100, 50, 0, 999]
    rows["V5"] = [0, 2, 1, 1, 0, 3, -1, 0, 2, 3]
    train, later = rows.iloc[:8], rows.iloc[8:]
    labels = [1, 0, 0, 1, 0, 0, 0, 0]

    model = make_logistic_model(
        class_weight="balanced", log_amount=log_amount, zero_flag=zero_flag
    ).fit(train, labels)
    expected = make_pipeline(
        make_preprocessor(log_amount=log_amount, zero_flag=zero_flag),
        LogisticRegression(
            solver="lbfgs", class_weight="balanced", max_iter=1000, tol=1e-8
        ),
    ).fit(train, labels)
    np.testing.assert_allclose(
        model.decision_function(later), expected.decision_function(later)
    )
    names = model["features"].get_feature_names_out().tolist()
    assert names[28:] == ["LogAmount" if log_amount else "Amount"] + (
        ["IsZeroAmount"] if zero_flag else []
    )
