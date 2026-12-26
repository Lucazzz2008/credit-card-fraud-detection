"""Choose validation cutoffs, score incoming payments and report review volume."""

from dataclasses import dataclass
from numbers import Integral

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

from fraud_detection.features import INPUT_COLUMNS

# Version 1 uses the balanced, standardized raw-amount model from Notebook 14.
# Keep the decision boundary independent of future shifts and their labels.
V1_CUTOFF = 22.531001471982407
SHIFT_TARGET = 83
SHIFT_HOURS = 12


def _check_limit(value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
        raise ValueError("Provide a nonnegative whole number of reviews.")


def feasible_cutoffs(scores: pd.Series, capacity: int) -> pd.Series:
    """Return one inclusive threshold per attainable validation alert count.

    Zero reviews is the no-intervention baseline. A threshold can only fall
    between distinct groups of scores. Leave as much room on either side
    as possible by choosing the midpoint of each gap.
    """
    _check_limit(capacity)
    if scores.empty or not scores.index.is_unique:
        raise ValueError("Provide scores with a unique index for each payment.")
    if scores.isna().any() or not np.isfinite(scores).all():
        raise ValueError("Every score must be finite.")

    ranked = scores.sort_values(ascending=False).to_numpy(dtype=float)
    cutoffs = {0: np.inf}
    for k in range(1, min(capacity, len(ranked)) + 1):
        included = ranked[k - 1]
        if k == len(ranked):
            cutoffs[k] = included
            break
        excluded = ranked[k]
        if included == excluded:
            continue
        midpoint = included / 2 + excluded / 2
        # Adjacent floats may have no representable midpoint.
        cutoffs[k] = midpoint if excluded < midpoint <= included else included

    return pd.Series(cutoffs, name="cutoff").rename_axis("reviews")


@dataclass(frozen=True)
class ReviewPolicy:
    """Use the fitted logistic margin for an immediate review decision."""

    model: Pipeline
    cutoff: float

    def __post_init__(self) -> None:
        classifier = self.model["classifier"]
        if not isinstance(classifier, LogisticRegression):
            raise TypeError("Expected a logistic regression pipeline.")
        check_is_fitted(classifier)
        if not np.array_equal(classifier.classes_, [0, 1]):
            raise ValueError("Expected binary labels with fraud coded as 1.")
        if not np.isfinite(self.cutoff):
            raise ValueError("The review cutoff must be finite.")

    def decide(self, payments: pd.DataFrame) -> pd.DataFrame:
        """Return the unrounded linear score and alert for each payment."""
        inputs = payments.loc[:, INPUT_COLUMNS]
        if (inputs["Amount"] < 0).any() or not np.isfinite(inputs.to_numpy()).all():
            raise ValueError("Expected finite inputs and nonnegative amounts.")
        margin = self.model.decision_function(inputs)
        if not np.isfinite(margin).all():
            raise ValueError("Each payment needs a finite margin.")
        return pd.DataFrame(
            {"margin": margin, "alert": margin >= self.cutoff}, index=payments.index
        )


def workload_by_shift(
    seconds: pd.Series, alerts: pd.Series, *, target: int = SHIFT_TARGET
) -> pd.DataFrame:
    """Count every alert per observed 12-hour window, including excess work."""
    _check_limit(target)
    if not seconds.index.is_unique or not seconds.index.equals(alerts.index):
        raise ValueError("Times and alerts need matching unique payment indices.")
    if seconds.isna().any() or not np.isfinite(seconds).all() or (seconds < 0).any():
        raise ValueError("Provide finite, nonnegative elapsed seconds.")
    if not alerts.isin([0, 1]).all():
        raise ValueError("Each payment needs a binary review decision.")

    start = (seconds // (SHIFT_HOURS * 3600)).astype(int) * SHIFT_HOURS
    counts = alerts.astype(int).groupby(start.rename("start_hour")).sum()
    return pd.DataFrame({"alerts": counts, "excess": (counts - target).clip(lower=0)})
