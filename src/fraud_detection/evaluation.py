"""Evaluate binary fraud alerts after revealing the true labels."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix


def top_k_alerts(scores: pd.Series, k: int) -> pd.Series:
    """Flag exactly k payments in a completed window. Earlier rows win ties."""
    if (
        isinstance(k, bool)
        or not isinstance(k, (int, np.integer))
        or not 1 <= k <= len(scores)
    ):
        raise ValueError("Review capacity must be an integer from 1 to the batch size.")
    if not scores.index.is_unique:
        raise ValueError("Each payment needs a unique index.")
    if scores.isna().any() or not np.isfinite(scores).all():
        raise ValueError("Every payment needs a finite score.")

    selected = scores.nlargest(k, keep="first")
    return pd.Series(scores.index.isin(selected.index), index=scores.index)


@dataclass(frozen=True)
class AlertReport:
    """Counts for one evaluation window. Undefined ratios return None."""

    tn: int  # Legitimate payment, no alert
    fp: int  # Legitimate payment, alert
    fn: int  # Fraud, no alert
    tp: int  # Fraud, alert

    @property
    def alerts(self) -> int:
        return self.tp + self.fp

    @property
    def frauds(self) -> int:
        return self.tp + self.fn

    @property
    def accuracy(self) -> float:
        total = self.tn + self.fp + self.fn + self.tp
        return (self.tn + self.tp) / total

    @property
    def precision(self) -> float | None:
        return self.tp / self.alerts if self.alerts else None

    @property
    def recall(self) -> float | None:
        return self.tp / self.frauds if self.frauds else None

    @property
    def f1(self) -> float | None:
        denominator = 2 * self.tp + self.fp + self.fn
        return 2 * self.tp / denominator if denominator else None


def evaluate_alerts(y_true, y_pred) -> AlertReport:
    """Compare one 0/1 decision per payment, in the same order as its label."""
    if (
        isinstance(y_true, pd.Series)
        and isinstance(y_pred, pd.Series)
        and not y_true.index.equals(y_pred.index)
    ):
        raise ValueError("Payment indices must match in the same order.")

    for values in (y_true, y_pred):
        if np.ndim(values) != 1 or not len(values):
            raise ValueError("Provide a nonempty, one-dimensional list of labels.")
        if not np.isin(values, [0, 1]).all():
            raise ValueError("Labels and predictions must be 0 or 1.")
    if len(y_true) != len(y_pred):
        raise ValueError("Each payment needs one prediction and one true label.")

    # Fix the row and column order even if one class is absent in this window.
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = matrix.ravel()
    return AlertReport(int(tn), int(fp), int(fn), int(tp))
