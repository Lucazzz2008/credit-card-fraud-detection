"""Exercise the whole scoring path with invented payments only."""

import numpy as np
import pandas as pd

from fraud_detection.features import INPUT_COLUMNS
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
