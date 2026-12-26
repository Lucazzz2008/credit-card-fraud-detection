"""Exercise the simulator's decision rule with invented inputs only."""

import numpy as np
import pandas as pd
import pytest

from fraud_detection.features import INPUT_COLUMNS
from fraud_detection.models import make_forest_model, make_logistic_model
from fraud_detection.policy import ReviewPolicy


@pytest.fixture
def examples():
    payments = pd.DataFrame(0.0, index=[7, 2, 5, 1], columns=INPUT_COLUMNS)
    payments["Amount"] = [0, 15, 35, 55]
    model = make_logistic_model(
        class_weight="balanced", log_amount=False, zero_flag=False
    ).fit(payments, [0, 0, 1, 1])
    return model, payments


def test_replay_ignores_label_time_and_other_payments(examples):
    model, payments = examples
    policy = ReviewPolicy(model, cutoff=0)
    batch = policy.decide(payments)
    assert batch["alert"].tolist() == [False, False, True, True]
    for label in [0, 1]:
        single = policy.decide(payments.loc[[5]].assign(Class=label, Time=10))
        pd.testing.assert_frame_equal(single, batch.loc[[5]])


def test_margin_at_boundary_qualifies_and_just_below_does_not(examples):
    model, payments = examples
    margin = model.decision_function(payments)[1]
    assert ReviewPolicy(model, margin).decide(payments).at[2, "alert"]
    higher = np.nextafter(margin, np.inf)
    assert not ReviewPolicy(model, higher).decide(payments).at[2, "alert"]


def test_every_qualifying_payment_receives_an_alert(examples):
    model, payments = examples
    busy = pd.concat([payments.loc[[1]]] * 90, ignore_index=True)
    assert ReviewPolicy(model, cutoff=0).decide(busy)["alert"].sum() == 90


@pytest.mark.parametrize("invalid", [-1, np.nan, np.inf])
def test_replay_rejects_invalid_amounts(examples, invalid):
    model, payments = examples
    with pytest.raises(ValueError, match="nonnegative"):
        ReviewPolicy(model, cutoff=0).decide(payments.assign(Amount=invalid))


def test_rejects_a_score_with_the_wrong_meaning(examples):
    model, payments = examples
    with pytest.raises(TypeError, match="logistic"):
        ReviewPolicy(make_forest_model(), cutoff=0)
    with pytest.raises(ValueError, match="cutoff"):
        ReviewPolicy(model, cutoff=np.nan)
    model.fit(payments, [1, 1, 2, 2])
    with pytest.raises(ValueError, match="binary"):
        ReviewPolicy(model, cutoff=0)
