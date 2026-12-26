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


def test_prefix_excludes_all_rows_at_the_boundary_and_later_labels(tmp_path):
    source = tmp_path / "payments.csv"
    earlier = [5, *([0] * 28), 15, 1]
    reserved = [10, *([0] * 28), 99, "unavailable"]
    with source.open("w", newline="") as file:
        csv.writer(file).writerows([HEADER, earlier, earlier, reserved, reserved])
    prefix = load_transactions(source, before_seconds=10)
    assert prefix["Time"].tolist() == [5, 5]
    assert prefix["Class"].tolist() == [1, 1]


def test_prefix_rejects_out_of_order_payments(tmp_path):
    source = tmp_path / "payments.csv"
    with source.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(HEADER)
        for time in [5, 10, 7]:
            writer.writerow([time, *([0] * 28), 1, 0])
    with pytest.raises(ValueError, match="chronological"):
        load_transactions(source, before_seconds=10)


@pytest.mark.parametrize("cutoff", [0, -1, True, 1.5, float("nan")])
def test_invalid_prefix_never_falls_back_to_the_full_file(tmp_path, cutoff):
    with pytest.raises(ValueError, match="seconds"):
        load_transactions(tmp_path / "missing.csv", before_seconds=cutoff)
