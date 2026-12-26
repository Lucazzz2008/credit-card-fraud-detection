"""Check immediate cutoffs and shift workloads on invented payments."""

import numpy as np
import pandas as pd
import pytest

from fraud_detection.policy import feasible_cutoffs, workload_by_shift


def test_cutoffs_reproduce_counts_without_splitting_ties():
    scores = pd.Series([0.3, 0.9, 0.7, 0.1, 0.7], index=[60, 30, 40, 20, 10])
    cutoffs = feasible_cutoffs(scores, capacity=83)

    assert list(cutoffs.index) == [0, 1, 3, 4, 5]
    assert cutoffs.loc[0] == np.inf
    assert cutoffs.loc[[1, 3, 4]].tolist() == pytest.approx([0.8, 0.5, 0.2])
    for count, cutoff in cutoffs.items():
        assert (scores >= cutoff).sum() == count

    # The second and third payments in the ranking must be flagged together.
    assert list(feasible_cutoffs(scores, capacity=2).index) == [0, 1]
    assert list(feasible_cutoffs(scores, capacity=0).index) == [0]


def test_adjacent_scores_do_not_round_the_cutoff_down_to_the_lower_score():
    scores = pd.Series([0.5, np.nextafter(0.5, 1.0)])
    cutoff = feasible_cutoffs(scores, capacity=1).loc[1]
    assert (scores >= cutoff).tolist() == [False, True]


@pytest.mark.parametrize("capacity", [True, -1, 1.5])
def test_reject_invalid_capacity(capacity):
    with pytest.raises(ValueError):
        feasible_cutoffs(pd.Series([0.9]), capacity)


@pytest.mark.parametrize(
    "scores",
    [
        pd.Series(dtype=float),
        pd.Series([0.8, 0.7], index=[1, 1]),
        pd.Series([np.nan]),
        pd.Series([np.inf]),
    ],
)
def test_reject_invalid_scores(scores):
    with pytest.raises(ValueError):
        feasible_cutoffs(scores, capacity=1)


def test_shift_boundary_resets_workload_without_capping_alerts():
    boundary = 36 * 3600
    seconds = pd.Series([boundary - 1] * 90 + [boundary, boundary + 1])
    alerts = pd.Series([True] * 91 + [False])
    shifts = workload_by_shift(seconds, alerts)

    assert list(shifts.index) == [24, 36]
    assert shifts["alerts"].tolist() == [90, 1]
    assert shifts["excess"].tolist() == [7, 0]


def test_custom_target_changes_only_the_reported_excess():
    seconds = pd.Series([0, 60, 120], index=[30, 10, 20])
    alerts = pd.Series([1, 0, 1], index=seconds.index)
    shifts = workload_by_shift(seconds, alerts, target=1)
    assert shifts.loc[0, "alerts"] == 2
    assert shifts.loc[0, "excess"] == 1


@pytest.mark.parametrize(
    ("seconds", "alerts"),
    [
        (pd.Series([0, 1]), pd.Series([1, 0], index=[1, 0])),
        (pd.Series([-1]), pd.Series([1])),
        (pd.Series([np.nan]), pd.Series([1])),
        (pd.Series([np.inf]), pd.Series([1])),
        (pd.Series([0]), pd.Series([2])),
    ],
)
def test_reject_invalid_shift_inputs(seconds, alerts):
    with pytest.raises(ValueError):
        workload_by_shift(seconds, alerts)
