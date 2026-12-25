"""Check the review budget search on invented payments."""

import pandas as pd
import pytest

from fraud_detection.costs import estimate_cost
from fraud_detection.evaluation import top_k_alerts
from fraud_detection.review import best_budget, review_curve

RATES = {"prevented_fraction": 0.5, "review_cost": 3, "extra_false_alert_cost": 5}


def test_curve_matches_independent_queues_including_score_ties():
    # The legitimate payment comes first in the tie despite its larger index.
    index = [90, 40, 20, 10]
    scores = pd.Series([0.8, 0.9, 0.8, 0.1], index=index)
    labels = pd.Series([0, 1, 1, 1], index=index)
    amounts = pd.Series([500, 20, 40, 6], index=index)
    curve = review_curve(scores, labels, amounts, **RATES)

    assert list(curve.index) == [0, 1, 2, 3, 4]
    assert curve["savings"].tolist() == pytest.approx([0, 7, -1, 16, 16])
    assert curve.loc[0, "cost"] == 66
    for k in range(1, 5):
        selected = top_k_alerts(scores, k)
        caught = selected & labels.eq(1)
        assert curve.loc[k, "caught"] == caught.sum()
        assert curve.loc[k, "false_alerts"] == k - caught.sum()
        assert curve.loc[k, "flagged_amount"] == amounts[caught].sum()
        assert curve.loc[k, "cost"] == estimate_cost(
            total_fraud_amount=66,
            flagged_fraud_amount=amounts[caught].sum(),
            reviews=k,
            false_alerts=k - caught.sum(),
            **RATES,
        )

    # A bad second review precedes a larger gain. The fourth breaks even.
    assert [best_budget(curve, k) for k in range(5)] == [0, 1, 1, 3, 3]


@pytest.mark.parametrize(
    ("discount", "expected"), [(-1, 0), (0, 0), (5e-9, 0), (5e-7, 1)]
)
def test_zero_reviews_and_absolute_tie_tolerance(discount, expected):
    rates = RATES | {"review_cost": 3 - discount}
    curve = review_curve(pd.Series([0.9]), pd.Series([1]), pd.Series([6]), **rates)
    assert best_budget(curve, 1) == expected


@pytest.mark.parametrize("capacity", [-1, 2, True, 0.5])
def test_capacity_bounds(capacity):
    curve = review_curve(pd.Series([0.8]), pd.Series([0]), pd.Series([45]), **RATES)
    with pytest.raises(ValueError):
        best_budget(curve, capacity)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("scores", pd.Series([float("inf"), 0])),
        ("amounts", pd.Series([2, float("nan")])),
        ("amounts", pd.Series([-1, 3])),
        ("labels", pd.Series([0, 2])),
        ("labels", pd.Series([0, 1], index=[1, 0])),
        ("amounts", pd.Series([2, 3], index=[0, 2])),
        ("prevented_fraction", 1.1),
        ("extra_false_alert_cost", -1),
    ],
)
def test_reject_invalid_inputs(field, value):
    inputs = {
        "scores": pd.Series([0.9, 0.1]),
        "labels": pd.Series([1, 0]),
        "amounts": pd.Series([6, 3]),
        **RATES,
    }
    with pytest.raises(ValueError):
        review_curve(**(inputs | {field: value}))


@pytest.mark.parametrize("index", [[], [4, 4]])
def test_require_nonempty_unique_payment_index(index):
    zeros = pd.Series(0, index=index)
    with pytest.raises(ValueError):
        review_curve(zeros, zeros, zeros, **RATES)
