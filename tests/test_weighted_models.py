"""Compare training weights and alert budgets on invented payments."""

import numpy as np
import pandas as pd
import pytest

from fraud_detection.evaluation import top_k_alerts
from fraud_detection.features import INPUT_COLUMNS
from fraud_detection.models import (
    fraud_amount_weights,
    make_forest_model,
    make_logistic_model,
)


def test_balanced_logistic_matches_manual_training_weights():
    # Six payments: four legitimate and two frauds. Each class gets weight 3.
    train = pd.DataFrame(0.0, index=range(6), columns=INPUT_COLUMNS)
    train["Amount"] = [1, 10, 20, 40, 100, 200]
    labels = [0, 1, 0, 0, 1, 0]
    balanced = make_logistic_model(class_weight="balanced").fit(train, labels)
    manual = make_logistic_model()
    assert manual["classifier"].class_weight is None
    manual.fit(
        train, labels, classifier__sample_weight=[0.75, 1.5, 0.75, 0.75, 1.5, 0.75]
    )
    np.testing.assert_allclose(
        balanced.predict_proba(train), manual.predict_proba(train)
    )


def test_amount_weights_redistribute_only_the_fraud_weight():
    labels = pd.Series([1, 0, 1, 1], index=[30, 20, 40, 10])
    amounts = pd.Series([0, 999, 20, 40], index=labels.index)
    weights = fraud_amount_weights(labels, amounts)

    # The mean fraud amount is 20. Even the zero-amount fraud keeps weight 0.5.
    assert weights.index.equals(labels.index)
    np.testing.assert_allclose(weights, [0.5, 1.0, 1.0, 1.5])
    assert weights[labels == 1].sum() == pytest.approx(3)


@pytest.mark.parametrize(
    ("labels", "amounts"),
    [
        ([0, 0], [10, 20]),
        ([0, 1], [10, 0]),
        ([2, 1], [10, 20]),
        ([0, 1], [-1, 20]),
        ([0, 1], [10, np.inf]),
        ([0, 1], [np.nan, 20]),
    ],
)
def test_amount_weights_reject_invalid_training_data(labels, amounts):
    with pytest.raises(ValueError):
        fraud_amount_weights(pd.Series(labels), pd.Series(amounts))


def test_amount_weights_require_matching_unique_indices():
    labels = pd.Series([0, 1], index=[10, 20])
    amounts = pd.Series([30, 60], index=[20, 10])
    with pytest.raises(ValueError):
        fraud_amount_weights(labels, amounts)
    labels.index = amounts.index = [10, 10]
    with pytest.raises(ValueError):
        fraud_amount_weights(labels, amounts)


def test_forest_replays_the_same_features_and_scores():
    train = pd.DataFrame(0.0, index=range(8), columns=INPUT_COLUMNS)
    train["Amount"] = [0, 10, 19, 30, 40, 80, 100, 130]
    model = make_forest_model(n_estimators=5).fit(train, [0, 0, 0, 1, 0, 1, 1, 1])
    assert model["classifier"].random_state == 42
    assert len(model["classifier"].estimators_) == 5
    features = model["features"].transform(train).to_numpy()
    assert features.shape == (8, 30)
    trees = model["classifier"].estimators_
    votes = [tree.predict_proba(features)[:, 1] for tree in trees]
    scores = model.predict_proba(train)
    np.testing.assert_allclose(scores[:, 1], np.mean(votes, axis=0))
    np.testing.assert_allclose(model.predict_proba(train.iloc[[3]]), scores[[3]])


def test_top_k_resolves_ties_by_input_order_and_keeps_the_index():
    scores = pd.Series([0.3, 0.8, 0.8, 0.9], index=[50, 40, 10, 20])
    alerts = top_k_alerts(scores, 2)
    assert alerts.dtype == bool
    assert alerts.index.equals(scores.index)
    assert alerts.tolist() == [False, True, False, True]
    assert top_k_alerts(scores, 1).sum() == 1
    assert top_k_alerts(scores, len(scores)).all()


@pytest.mark.parametrize("k", [0, -1, 3, 1.5, True])
def test_top_k_rejects_invalid_budgets(k):
    with pytest.raises(ValueError):
        top_k_alerts(pd.Series([0.2, 0.7]), k)


@pytest.mark.parametrize(
    "scores",
    [
        pd.Series([0.1, np.nan]),
        pd.Series([np.inf, 0.5]),
        pd.Series([0.1, 0.5], index=[1, 1]),
    ],
)
def test_top_k_rejects_invalid_scores_or_duplicate_indices(scores):
    with pytest.raises(ValueError):
        top_k_alerts(scores, 1)
