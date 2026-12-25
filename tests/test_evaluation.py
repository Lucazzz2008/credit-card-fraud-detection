"""Check fraud metrics by hand on invented payments."""

import numpy as np
import pandas as pd
import pytest

from fraud_detection.evaluation import evaluate_alerts


def test_alerts_and_frauds_have_different_denominators():
    # Six legitimate payments followed by four frauds.
    actual = pd.Series([0, 0, 0, 0, 0, 0, 1, 1, 1, 1], index=range(20, 30))
    predicted = np.array([0, 0, 0, 0, 1, 1, 0, 1, 1, 1])
    result = evaluate_alerts(actual, predicted)

    assert (result.tn, result.fp, result.fn, result.tp) == (4, 2, 1, 3)
    assert result.alerts == 5
    assert result.frauds == 4
    assert result.accuracy == pytest.approx(7 / 10)
    assert result.precision == pytest.approx(3 / 5)
    assert result.recall == pytest.approx(3 / 4)
    assert result.f1 == pytest.approx(6 / 9)


def test_no_alerts_when_fraud_exists():
    result = evaluate_alerts([0, 0, 1], [0, 0, 0])
    assert result.precision is None
    assert result.recall == 0
    assert result.f1 == 0


def test_only_false_alerts_when_no_fraud_exists():
    result = evaluate_alerts([0, 0], [1, 0])
    assert result.precision == 0
    assert result.recall is None
    assert result.f1 == 0


def test_no_fraud_and_no_alerts():
    result = evaluate_alerts([0, 0], [0, 0])
    assert result.accuracy == 1
    assert result.precision is None
    assert result.recall is None
    assert result.f1 is None


@pytest.mark.parametrize(
    ("actual", "predicted"),
    [
        ([], []),
        ([0, 1], [0]),
        ([0, 2], [0, 1]),
        ([0, 1], [0, 0.6]),
        ([0, 1], [[0], [1]]),
    ],
)
def test_reject_invalid_labels_or_lengths(actual, predicted):
    with pytest.raises(ValueError):
        evaluate_alerts(actual, predicted)


def test_reject_misaligned_payments():
    actual = pd.Series([0, 1], index=[20, 21])
    predicted = pd.Series([0, 1], index=[21, 20])
    with pytest.raises(ValueError):
        evaluate_alerts(actual, predicted)
