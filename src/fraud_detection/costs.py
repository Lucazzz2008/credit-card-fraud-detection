"""Compare review policies using observed totals and hypothetical costs."""

from math import isfinite
from numbers import Integral, Real


def estimate_cost(
    *,
    total_fraud_amount: float,
    flagged_fraud_amount: float,
    reviews: int,
    false_alerts: int,
    prevented_fraction: float,
    review_cost: float,
    extra_false_alert_cost: float,
) -> float:
    """Estimate remaining fraud exposure plus the cost of handling alerts.

    Assume all unflagged fraud is lost. Each review incurs the base cost.
    A legitimate payment sent for review incurs the extra cost as well.
    Keep all amounts in the same units and round only for display.
    """
    for count in (reviews, false_alerts):
        if isinstance(count, bool) or not isinstance(count, Integral) or count < 0:
            raise ValueError(
                "Review and false alert counts must be nonnegative integers."
            )
    if false_alerts > reviews:
        raise ValueError("False alerts cannot exceed the number of reviews.")

    for value in (
        total_fraud_amount,
        flagged_fraud_amount,
        prevented_fraction,
        review_cost,
        extra_false_alert_cost,
    ):
        if (
            isinstance(value, bool)
            or not isinstance(value, Real)
            or not isfinite(value)
            or value < 0
        ):
            raise ValueError(
                "Amounts, costs and fractions must be finite and nonnegative."
            )
    if prevented_fraction > 1:
        raise ValueError("The prevented fraction must be between 0 and 1.")
    if flagged_fraud_amount > total_fraud_amount:
        raise ValueError("Flagged fraud cannot exceed the total fraud amount.")
    if reviews == false_alerts and flagged_fraud_amount > 0:
        raise ValueError("Flagged fraud amount requires at least one flagged fraud.")

    remaining_loss = total_fraud_amount - prevented_fraction * flagged_fraud_amount
    review_bill = reviews * review_cost
    false_alert_bill = false_alerts * extra_false_alert_cost
    return remaining_loss + review_bill + false_alert_bill
