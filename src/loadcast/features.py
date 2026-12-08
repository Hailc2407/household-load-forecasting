"""Day-ahead design matrices built from a panel ``y[day, hour, series]``.

The forecast for day ``d`` is issued after the last reading of day ``d - 1``:
every feature of a row with target day ``d`` uses only readings of days
``d - 28, ..., d - 1`` and the calendar of day ``d``. Rows are ordered by day,
then hour, then series.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import holidays
import numpy as np

HISTORY = 28
LAGS = (1, 2, 7, 14)
CALENDAR = ("hour", "weekday", "holiday", "holiday_lag1")
LOAD = ("lag1", "lag2", "lag7", "lag14", "hour_mean7", "day_mean1", "mean7", "last", "level28")
FEATURES = CALENDAR + LOAD
MIN_LEVEL = 0.01


def belgian_holidays(year: int) -> set[str]:
    """National public holidays of Belgium (``holidays`` package, ``holidays.Belgium``)."""
    return {d.isoformat() for d in holidays.Belgium(years=year)}


@dataclass(frozen=True)
class Calendar:
    """Weekday (Monday = 0) and public-holiday flag of each panel day."""

    weekday: np.ndarray
    holiday: np.ndarray

    @classmethod
    def from_days(cls, days) -> "Calendar":
        parsed = [date.fromisoformat(str(d)) for d in days]
        public = set().union(*(belgian_holidays(y) for y in {d.year for d in parsed}))
        return cls(np.array([d.weekday() for d in parsed]),
                   np.array([d.isoformat() in public for d in parsed], dtype=float))


@dataclass(frozen=True)
class Design:
    """Features ``X``, target ``y``, the per-row ``level`` used for scaling and the row index."""

    X: np.ndarray
    y: np.ndarray
    level: np.ndarray
    day: np.ndarray
    hour: np.ndarray
    series: np.ndarray


def design(y: np.ndarray, calendar: Calendar, target_days: np.ndarray, scaled: bool = True) -> Design:
    """Rows for all hours and series of ``target_days`` (each at least ``HISTORY``).

    ``level28`` is the mean reading of the series over the 28 days before the
    target day (floored at ``MIN_LEVEL``). With ``scaled=True`` the target and
    every load feature except ``level28`` are divided by it, so that a single
    model can serve series of very different size.
    """
    target_days = np.asarray(target_days)
    if target_days.min() < HISTORY or target_days.max() >= y.shape[0]:
        raise ValueError("target days need 28 days of history inside the panel")
    n_days, n_series = target_days.size, y.shape[2]
    d = target_days
    level = np.maximum(np.stack([y[t - HISTORY:t].mean(axis=(0, 1)) for t in d]), MIN_LEVEL)
    per_hour = {
        "lag1": y[d - 1], "lag2": y[d - 2], "lag7": y[d - 7], "lag14": y[d - 14],
        "hour_mean7": np.stack([y[t - 7:t].mean(axis=0) for t in d]),
    }
    per_day = {
        "day_mean1": y[d - 1].mean(axis=1),
        "mean7": np.stack([y[t - 7:t].mean(axis=(0, 1)) for t in d]),
        "last": y[d - 1, 23],
        "level28": level,
    }
    shape = (n_days, 24, n_series)
    columns = {
        "hour": np.broadcast_to(np.arange(24)[None, :, None], shape),
        "weekday": np.broadcast_to(calendar.weekday[d][:, None, None], shape),
        "holiday": np.broadcast_to(calendar.holiday[d][:, None, None], shape),
        "holiday_lag1": np.broadcast_to(calendar.holiday[d - 1][:, None, None], shape),
    }
    scale = level[:, None, :] if scaled else np.ones((n_days, 1, n_series))
    for name, value in per_hour.items():
        columns[name] = value / scale
    for name, value in per_day.items():
        columns[name] = np.broadcast_to((value if name == "level28" else value / scale[:, 0])[:, None, :], shape)
    X = np.stack([columns[name].reshape(-1) for name in FEATURES], axis=1)
    rows = np.indices(shape).reshape(3, -1)
    return Design(X, (y[d] / scale).reshape(-1), np.broadcast_to(scale, shape).reshape(-1),
                  d[rows[0]], rows[1], rows[2])


def to_panel(values: np.ndarray, n_days: int, n_series: int) -> np.ndarray:
    """Inverse of the row ordering of :func:`design`: an array of shape ``(n_days, 24, n_series, ...)``."""
    return values.reshape(n_days, 24, n_series, *values.shape[1:])
