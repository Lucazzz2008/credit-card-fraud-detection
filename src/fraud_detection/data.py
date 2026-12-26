"""Load the ULB credit card dataset and report aggregate checks only."""

from pathlib import Path

import numpy as np
import pandas as pd

COMPONENTS = [f"V{i}" for i in range(1, 29)]
COLUMNS = ["Time", *COMPONENTS, "Amount", "Class"]


def load_transactions(path: Path, *, before_seconds: int | None = None) -> pd.DataFrame:
    """Load the full CSV or just the chronological prefix before a cutoff.

    For a prefix, inspect the clock alone first. Never load the later labels
    or features into the development frame. Equal timestamps stay together.
    """
    nrows = None
    if before_seconds is not None:
        if (
            isinstance(before_seconds, bool)
            or not isinstance(before_seconds, (int, np.integer))
            or before_seconds <= 0
        ):
            raise ValueError("Provide a positive whole number of seconds.")
        seconds = pd.read_csv(path, usecols=["Time"])["Time"]
        if (
            not pd.api.types.is_numeric_dtype(seconds)
            or not np.isfinite(seconds).all()
            or not seconds.is_monotonic_increasing
        ):
            raise ValueError("The prefix requires finite, chronological Time values.")
        nrows = int(seconds.searchsorted(before_seconds, side="left"))
    transactions = pd.read_csv(path, nrows=nrows)
    if list(transactions.columns) != COLUMNS or not isinstance(
        transactions.index, pd.RangeIndex
    ):
        raise ValueError("Expected the ULB schema with Time, V1–V28, Amount and Class.")
    if transactions.empty:
        raise ValueError("The dataset contains no transactions.")
    if not transactions.select_dtypes(exclude="number").empty:
        raise ValueError("All transaction fields must be numeric.")
    if not np.isfinite(transactions.to_numpy()).all():
        raise ValueError("Found missing or infinite values.")
    if not transactions["Class"].isin([0, 1]).all():
        raise ValueError("Class must contain only 0 or 1.")
    if (transactions[["Time", "Amount"]] < 0).any().any():
        raise ValueError("Time and Amount must be nonnegative.")
    return transactions


def summarize(transactions: pd.DataFrame) -> str:
    """Describe the class balance, timing and repeated rows in a validated file."""
    total = len(transactions)
    frauds = int(transactions["Class"].sum())
    seconds = transactions["Time"]
    hours = (seconds.max() - seconds.min()) / 3600
    repeats = transactions.duplicated().sum()
    return (
        f"Transactions: {total:,}\n"
        f"Legitimate: {total - frauds:,}\n"
        f"Fraud: {frauds:,} ({frauds / total:.4%})\n"
        f"Time span: {hours:.2f} hours\n"
        f"Ordered by elapsed time: {seconds.is_monotonic_increasing}\n"
        f"Repeated rows after the first occurrence: {repeats:,}"
    )


if __name__ == "__main__":
    source = Path("data/raw/creditcard.csv")
    if not source.is_file():
        raise SystemExit(
            f"Place the ULB CSV at {source} and run from the project root."
        )
    print(summarize(load_transactions(source)))
