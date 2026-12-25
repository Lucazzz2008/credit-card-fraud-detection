"""Check hypothetical review costs using invented totals."""

import pytest

from fraud_detection.costs import estimate_cost


def example_cost(**changes):
    scenario = {
        "total_fraud_amount": 100,
        "flagged_fraud_amount": 40,
        "reviews": 4,
        "false_alerts": 1,
        "prevented_fraction": 0.5,
        "review_cost": 3,
        "extra_false_alert_cost": 5,
    }
    return estimate_cost(**(scenario | changes))


def test_every_review_costs_three_and_only_false_alerts_cost_five_more():
    # Prevent half of 40. Pay for four reviews and one false alert.
    assert example_cost() == 80 + 4 * 3 + 5


@pytest.mark.parametrize(("fraction", "loss"), [(0, 100), (1, 60)])
def test_prevention_applies_only_to_flagged_fraud(fraction, loss):
    assert example_cost(prevented_fraction=fraction) == loss + 17


def test_no_reviews_leaves_full_fraud_amount():
    assert example_cost(reviews=0, false_alerts=0, flagged_fraud_amount=0) == 100


def test_only_false_alerts_cannot_prevent_fraud_loss():
    assert example_cost(false_alerts=4, flagged_fraud_amount=0) == 100 + 4 * (3 + 5)
    with pytest.raises(ValueError):
        example_cost(false_alerts=4, flagged_fraud_amount=40)


def test_equal_review_queues_break_even():
    # Flagging 20 more prevents 10 more, exactly offsetting two extra false alerts.
    assert example_cost(flagged_fraud_amount=60, false_alerts=3) == example_cost()


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("total_fraud_amount", -1),
        ("total_fraud_amount", float("inf")),
        ("flagged_fraud_amount", -1),
        ("flagged_fraud_amount", 101),
        ("flagged_fraud_amount", float("nan")),
        ("reviews", -1),
        ("reviews", 4.5),
        ("reviews", True),
        ("false_alerts", -1),
        ("false_alerts", 5),
        ("false_alerts", 1.5),
        ("false_alerts", False),
        ("prevented_fraction", -0.01),
        ("prevented_fraction", 1.01),
        ("prevented_fraction", float("nan")),
        ("review_cost", -1),
        ("review_cost", float("inf")),
        ("extra_false_alert_cost", -1),
        ("extra_false_alert_cost", float("nan")),
    ],
)
def test_reject_invalid_cost_inputs(field, value):
    with pytest.raises(ValueError):
        example_cost(**{field: value})
