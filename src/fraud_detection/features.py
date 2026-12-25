"""Chronological windows and reusable preprocessing for validated ULB transactions."""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from fraud_detection.data import COMPONENTS

INPUT_COLUMNS = [*COMPONENTS, "Amount"]
TRAIN_END = 24 * 3600
VALIDATION_END = 36 * 3600


def chronological_split(
    transactions: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Keep equal timestamps together and preserve the order within each tie."""
    ordered = transactions.sort_values("Time", kind="stable")
    seconds = ordered["Time"]
    if not np.isfinite(seconds).all() or (seconds < 0).any():
        raise ValueError("Time must contain finite, nonnegative elapsed seconds.")

    train = ordered.loc[seconds < TRAIN_END]
    validation = ordered.loc[(seconds >= TRAIN_END) & (seconds < VALIDATION_END)]
    test = ordered.loc[seconds >= VALIDATION_END]
    return train, validation, test


def _is_zero(amount: pd.DataFrame) -> pd.DataFrame:
    """Encode a zero payment as 1 and any other amount as 0."""
    return amount.eq(0).astype("int8")


def _output_name(branch: str, column: str) -> str:
    """Keep V1–V28 and name each amount output after its transformation."""
    return column if branch == "components" else branch


def make_preprocessor(
    *, log_amount: bool = True, zero_flag: bool = True
) -> ColumnTransformer:
    """Build an unfitted transformer. Fit only on the training inputs."""
    branches = [("components", StandardScaler(), COMPONENTS)]

    if log_amount:
        log_then_scale = make_pipeline(
            FunctionTransformer(np.log1p, feature_names_out="one-to-one"),
            StandardScaler(),
        )
        branches.append(("LogAmount", log_then_scale, ["Amount"]))
    else:
        branches.append(("Amount", StandardScaler(), ["Amount"]))

    if zero_flag:
        flag = FunctionTransformer(_is_zero, feature_names_out="one-to-one")
        branches.append(("IsZeroAmount", flag, ["Amount"]))

    # Only the named inputs enter the transformation, even if more columns arrive.
    return ColumnTransformer(
        branches, remainder="drop", verbose_feature_names_out=_output_name
    ).set_output(transform="pandas")
