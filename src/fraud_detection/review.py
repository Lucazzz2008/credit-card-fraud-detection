"""Evaluate every queue size in a completed, labeled validation window."""

from numbers import Integral

import numpy as np
import pandas as pd

from fraud_detection.costs import estimate_cost


def review_curve(
    scores: pd.Series,
    labels: pd.Series,
    amounts: pd.Series,
    *,
    prevented_fraction: float,
    review_cost: float,
    extra_false_alert_cost: float,
) -> pd.DataFrame:
    """Rank once by score, then price the first k reviews for every k including 0.

    Ties retain the original row order, as in top_k_alerts. Labels and amounts
    are used to evaluate the ranking after the order has been fixed.
    """
    if scores.empty or not scores.index.is_unique:
        raise ValueError("Provide at least one payment with a unique index per row.")
    if not scores.index.equals(labels.index) or not scores.index.equals(amounts.index):
        raise ValueError("Scores, labels and amounts need matching indices in order.")
    if scores.isna().any() or not np.isfinite(scores).all():
        raise ValueError("Every score must be finite.")
    if not labels.isin([0, 1]).all():
        raise ValueError("Labels must be 0 for legitimate payments or 1 for fraud.")
    if amounts.isna().any() or not np.isfinite(amounts).all() or (amounts < 0).any():
        raise ValueError("Amounts must be finite and nonnegative.")

    order = scores.sort_values(ascending=False, kind="stable").index
    fraud = labels.loc[order].to_numpy(dtype=int)
    values = amounts.loc[order].to_numpy(dtype=float)

    # Prepend zero so position k always describes exactly k reviews.
    caught = np.r_[0, fraud.cumsum()]
    flagged = np.r_[0.0, (fraud * values).cumsum()]
    reviews = pd.RangeIndex(len(scores) + 1, name="reviews")
    false_alerts = reviews.to_numpy() - caught
    costs = np.array(
        [
            estimate_cost(
                total_fraud_amount=flagged[-1],
                flagged_fraud_amount=flagged[k],
                reviews=k,
                false_alerts=false_alerts[k],
                prevented_fraction=prevented_fraction,
                review_cost=review_cost,
                extra_false_alert_cost=extra_false_alert_cost,
            )
            for k in reviews
        ]
    )
    return pd.DataFrame(
        {
            "caught": caught,
            "false_alerts": false_alerts,
            "flagged_amount": flagged,
            "cost": costs,
            "savings": costs[0] - costs,
        },
        index=reviews,
    )


def best_budget(curve: pd.DataFrame, capacity: int) -> int:
    """Return the smallest minimum-cost k from a review_curve up to capacity."""
    if (
        isinstance(capacity, bool)
        or not isinstance(capacity, Integral)
        or not 0 <= capacity < len(curve)
    ):
        raise ValueError("Capacity must be an integer from zero to the batch size.")
    costs = curve.loc[:capacity, "cost"]
    tied = np.isclose(costs, costs.min(), rtol=0, atol=1e-8)
    return int(costs.index[tied][0])
