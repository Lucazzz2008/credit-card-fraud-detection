"""Use invented records so the public test suite needs no transaction data."""

import csv

import pytest

from fraud_detection.data import load_transactions, summarize

HEADER = ["Time", *[f"V{i}" for i in range(1, 29)], "Amount", "Class"]


def test_summary_keeps_repeats_and_uses_all_rows(tmp_path):
    source = tmp_path / "sample.csv"
    first = [0, *([0] * 28), 25, 0]
    second = [3600, *([0] * 28), 99, 1]
    with source.open("w", newline="") as file:
        csv.writer(file).writerows([HEADER, first, first, second])

    data = load_transactions(source)
    assert len(data) == 3
    report = summarize(data)
    assert "Fraud: 1 (33.3333%)" in report
    assert "Time span: 1.00 hours" in report
    assert "Repeated rows after the first occurrence: 1" in report


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("Class", 2, "Class"),
        ("Time", -1, "nonnegative"),
        ("Amount", -5, "nonnegative"),
        ("V2", "", "missing"),
        ("V12", "inf", "infinite"),
        ("V28", "abc", "numeric"),
    ],
)
def test_invalid_field(tmp_path, field, value, message):
    source = tmp_path / "sample.csv"
    row = [0] * len(HEADER)
    row[HEADER.index(field)] = value
    with source.open("w", newline="") as file:
        csv.writer(file).writerows([HEADER, row])
    with pytest.raises(ValueError, match=message):
        load_transactions(source)


def test_wrong_schema(tmp_path):
    source = tmp_path / "other.csv"
    source.write_text("Time,Amount,Class\n0,12,0\n")
    with pytest.raises(ValueError, match="schema"):
        load_transactions(source)
