"""Evaluation protocol: data split, candidate models, the settings chosen on the validation period.

Target days run from 30 January 2022 (the first day with 28 days of history)
to 31 December 2022. Models are trained on days before 1 September, compared
on the validation period September to October, and the chosen settings are
evaluated on November to December by walk-forward forecasting with a refit
every ``REFIT_EVERY`` days.
"""
from __future__ import annotations

from collections.abc import Callable
from functools import partial

import numpy as np

from .models import LEVELS, Forecaster, boosting, ridge

FIRST_TRAIN = "2022-01-30"
VALIDATION = ("2022-09-01", "2022-10-31")
TEST = ("2022-11-01", "2022-12-31")
REFIT_EVERY = 28
MAX_ROWS = 400_000

CANDIDATES = {
    "ridge, raw": ("ridge", False, {"alpha": 1.0}),
    "ridge, scaled": ("ridge", True, {"alpha": 1.0}),
    "boosting, raw": ("boosting", False, {"max_iter": 200}),
    "boosting, scaled": ("boosting", True, {"max_iter": 200}),
    "boosting, scaled, slow": ("boosting", True, {"max_iter": 400, "learning_rate": 0.05, "min_samples_leaf": 100}),
    "boosting, scaled, shallow": ("boosting", True, {"max_iter": 200, "learning_rate": 0.05, "max_depth": 3}),
}
CHOSEN = {
    "individual": {"ridge": "ridge, raw", "boosting": "boosting, scaled, slow"},
    "aggregate": {"ridge": "ridge, raw", "boosting": "boosting, scaled, shallow"},
}


def days_between(days: np.ndarray, first: str, last: str) -> np.ndarray:
    """Indices of the panel days from ``first`` to ``last`` inclusive."""
    return np.flatnonzero((days >= first) & (days <= last))


def dsm_days(days: np.ndarray, weekday: np.ndarray) -> np.ndarray:
    """Indices of the 20 weekdays of April 2022 used in Example 4.3 of the demand-side management
    paper (Easter Monday, 18 April, excluded)."""
    april = days_between(days, "2022-04-01", "2022-04-30")
    return april[(weekday[april] < 5) & (days[april] != "2022-04-18")]


def forecaster(name: str, level: str, quantiles: bool = False) -> Callable[[], Forecaster]:
    """Factory of the candidate ``name``; ``level`` is ``"individual"`` (training rows capped at
    ``MAX_ROWS``) or ``"aggregate"``. With ``quantiles=True`` the boosting candidate is fitted
    with the pinball loss at the levels 0.1, 0.5 and 0.9."""
    kind, scaled, params = CANDIDATES[name]
    if kind == "ridge":
        if quantiles:
            raise ValueError("ridge gives point forecasts only")
        make = partial(lambda p: [ridge(**p)], params)
    elif quantiles:
        make = partial(lambda p: [boosting(q, **p) for q in LEVELS], params)
    else:
        make = partial(lambda p: [boosting(**p)], params)
    max_rows = MAX_ROWS if level == "individual" else None
    return partial(Forecaster, make, scaled, max_rows)
