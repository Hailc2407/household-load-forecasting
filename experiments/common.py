"""Paths and output helpers for the experiment scripts.

Import this module before NumPy or scikit-learn: it restricts numerical
libraries to one thread so that every run gives the same numbers.
"""
from __future__ import annotations

import os

for _variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                  "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_variable] = "1"

import csv  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = DATA / "raw"
PANEL = DATA / "fluvius_standard_2022.npz"
RESULTS = ROOT / "results"
REFERENCE = ROOT / "reference_results"
DOCS = ROOT / "docs"


def output_dir(name: str) -> Path:
    path = RESULTS / name
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_json(path: Path, data) -> None:
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def write_csv(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def print_table(rows: list[dict]) -> None:
    keys = list(rows[0])
    width = {k: max(len(k), *(len(str(r[k])) for r in rows)) for k in keys}
    print("  ".join(k.ljust(width[k]) for k in keys))
    for r in rows:
        print("  ".join(str(r[k]).ljust(width[k]) for k in keys))


def load_panel():
    """The panel built by experiments/data.py and its calendar."""
    from loadcast.data import Panel
    from loadcast.features import Calendar

    panel = Panel.load(PANEL)
    return panel, Calendar.from_days(panel.days)


def fmt(value: float) -> str:
    return f"{value:.6f}"
