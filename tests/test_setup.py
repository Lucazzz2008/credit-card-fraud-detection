"""Smoke test for the editable development installation."""

from pathlib import Path

import fraud_detection


def test_import_uses_this_checkout() -> None:
    """Catch an old installation or another checkout on the Python path."""
    project_root = Path(__file__).resolve().parents[1]
    expected_package = project_root / "src" / "fraud_detection"
    assert Path(fraud_detection.__file__).resolve().parent == expected_package
