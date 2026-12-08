"""Reference values and data location shared by the tests."""
import csv
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PANEL = ROOT / "data" / "fluvius_standard_2022.npz"


def reference_table(name: str) -> list[dict]:
    with open(ROOT / "reference_results" / name) as f:
        return list(csv.DictReader(f))


def close(computed: float, stored: str) -> bool:
    """Equal to the 6 decimals written by the experiment scripts."""
    return abs(computed - float(stored)) <= 1.5e-6 * max(1.0, abs(float(stored)))


requires_panel = pytest.mark.skipif(not PANEL.exists(), reason="run experiments/data.py first")
