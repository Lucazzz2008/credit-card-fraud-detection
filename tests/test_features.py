"""Check time boundaries and preprocessing with invented transactions."""

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from fraud_detection.features import (
    INPUT_COLUMNS,
    chronological_split,
    make_preprocessor,
)

COMPONENTS = [f"V{i}" for i in range(1, 29)]


@pytest.fixture
def transactions():
    # Intentionally unsorted, with ties at both cutoffs and two identical rows.
    rows = pd.DataFrame(
        {
            "Time": [129600, 86400, 0, 129599, 86399, 86400, 3600, 129600, 3600],
            "Amount": [25, 999, 0, 9, 99, 0, 9, 40, 9],
            "Class": [0, 1, 0, 0, 1, 0, 0, 1, 0],
        }
    )
    rows[COMPONENTS] = 7.0
    rows["V1"] = [0, 3, -1, 4, 1, 0, 0, 1, 0]
    return rows


def test_split_keeps_ties_in_order_and_preserves_repeats(transactions):
    original = transactions.copy()
    train, validation, test = chronological_split(transactions)

    assert_frame_equal(train, original.iloc[[2, 6, 8, 4]])
    assert_frame_equal(validation, original.iloc[[1, 5, 3]])
    assert_frame_equal(test, original.iloc[[0, 7]])
    assert_frame_equal(transactions, original)


@pytest.mark.parametrize("invalid_time", [-1, np.inf, np.nan])
def test_split_rejects_invalid_time(transactions, invalid_time):
    # A missing timestamp must not silently disappear from all three windows.
    transactions["Time"] = transactions["Time"].astype(float)
    transactions.loc[0, "Time"] = invalid_time
    with pytest.raises(ValueError, match="Time"):
        chronological_split(transactions)


@pytest.mark.parametrize("log_amount", [False, True])
@pytest.mark.parametrize("zero_flag", [False, True])
def test_features_match_training_math(transactions, log_amount, zero_flag):
    train, _, _ = chronological_split(transactions)
    original = train.copy()
    processor = make_preprocessor(log_amount=log_amount, zero_flag=zero_flag)
    features = processor.fit_transform(train)

    amount_name = "LogAmount" if log_amount else "Amount"
    expected = COMPONENTS + [amount_name]
    if zero_flag:
        expected.append("IsZeroAmount")
        np.testing.assert_array_equal(features["IsZeroAmount"], [1, 0, 0, 0])
    assert INPUT_COLUMNS == COMPONENTS + ["Amount"]
    assert list(features.columns) == expected
    assert features.index.equals(train.index)

    amount = np.log1p(train["Amount"]) if log_amount else train["Amount"]
    for name, values in [(amount_name, amount), ("V1", train["V1"])]:
        z_scores = (values - values.mean()) / values.std(ddof=0)
        np.testing.assert_allclose(features[name], z_scores, atol=1e-12)
    # The scaler maps a constant training column to zero.
    np.testing.assert_allclose(features[COMPONENTS[1:]], 0)
    assert_frame_equal(train, original)


def test_replay_uses_only_training_statistics_and_allowed_inputs(transactions):
    train, validation, _ = chronological_split(transactions)
    processor = make_preprocessor()
    training_features = processor.fit_transform(train)
    batch = processor.transform(validation)
    np.testing.assert_array_equal(batch["IsZeroAmount"], [0, 1, 0])

    # A payment must transform identically when replayed without its label or time.
    single = processor.transform(validation.iloc[[0]][INPUT_COLUMNS])
    assert_frame_equal(single, batch.iloc[[0]])
    log_train = np.log1p(train["Amount"])
    expected = (np.log1p(999) - log_train.mean()) / log_train.std(ddof=0)
    assert single["LogAmount"].iloc[0] == pytest.approx(expected)

    changed = validation.assign(Time=0, Class=0, ExtraCopy=True)
    assert_frame_equal(processor.transform(changed), batch)
    changed.loc[changed.index[-1], "Amount"] = 1_000_000
    assert_frame_equal(processor.transform(changed).iloc[[0]], single)
    assert_frame_equal(processor.transform(train), training_features)
