"""Baselines, ridge regression and gradient boosting for day-ahead forecasts, and the walk-forward loop."""
from __future__ import annotations

from collections.abc import Callable

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .features import CALENDAR, FEATURES, HISTORY, LOAD, Calendar, Design, design, to_panel

LEVELS = (0.1, 0.5, 0.9)
SEED = 0


def baselines(y: np.ndarray, days: np.ndarray) -> dict[str, np.ndarray]:
    """Persistence (same hour of the previous day), weekly seasonal naive (same hour one week
    earlier) and their average, each of shape ``(len(days), 24, n_series)``."""
    days = np.asarray(days)
    persistence, weekly = y[days - 1], y[days - 7]
    return {"persistence": persistence, "weekly": weekly, "average": 0.5 * (persistence + weekly)}


def empirical_quantiles(y: np.ndarray, days: np.ndarray, levels=LEVELS) -> np.ndarray:
    """Empirical quantiles of the readings at the same hour on the 28 previous days,
    shape ``(len(days), 24, n_series, len(levels))`` (linear interpolation, ``numpy.quantile``)."""
    windows = np.stack([y[d - HISTORY:d] for d in np.asarray(days)])
    return np.moveaxis(np.quantile(windows, levels, axis=1), 0, -1)


def ridge(alpha: float):
    """Ridge regression on one-hot hour and weekday, the two holiday flags and standardised load features."""
    hour_weekday = [FEATURES.index(c) for c in ("hour", "weekday")]
    flags = [FEATURES.index(c) for c in CALENDAR if c not in ("hour", "weekday")]
    load = [FEATURES.index(c) for c in LOAD]
    columns = ColumnTransformer([
        ("calendar", OneHotEncoder(categories=[list(range(24)), list(range(7))], sparse_output=False), hour_weekday),
        ("flags", "passthrough", flags),
        ("load", StandardScaler(), load),
    ])
    return make_pipeline(columns, Ridge(alpha=alpha))


def boosting(quantile: float | None = None, **params) -> HistGradientBoostingRegressor:
    """Histogram gradient boosting with squared loss, or pinball loss at level ``quantile``.
    Early stopping is off, so the fit is deterministic given the training rows."""
    loss = {"loss": "squared_error"} if quantile is None else {"loss": "quantile", "quantile": quantile}
    return HistGradientBoostingRegressor(**loss, early_stopping=False, random_state=SEED, **params)


class Forecaster:
    """One estimator per output column, fitted on the (possibly scaled) target of a :class:`Design`.

    ``make`` returns a list of unfitted estimators; with more than one, the
    outputs are quantiles and are sorted row by row (monotone rearrangement,
    Chernozhukov, Fernandez-Val and Galichon, 2010, doi:10.3982/ECTA7880).
    At most ``max_rows`` training rows are used, drawn without replacement
    with a fixed seed.
    """

    def __init__(self, make: Callable[[], list], scaled: bool = True, max_rows: int | None = None):
        self.make, self.scaled, self.max_rows = make, scaled, max_rows

    def fit(self, d: Design) -> "Forecaster":
        rows = np.arange(d.y.size)
        if self.max_rows is not None and rows.size > self.max_rows:
            rows = np.sort(np.random.default_rng(SEED).choice(rows.size, self.max_rows, replace=False))
        self.estimators = [e.fit(d.X[rows], d.y[rows]) for e in self.make()]
        return self

    def predict(self, d: Design) -> np.ndarray:
        out = np.stack([e.predict(d.X) for e in self.estimators], axis=1) * d.level[:, None]
        out = np.maximum(out, 0.0)
        return out[:, 0] if out.shape[1] == 1 else np.sort(out, axis=1)


def walk_forward(y: np.ndarray, calendar: Calendar, model: Callable[[], Forecaster], first_train: int,
                 test_days: np.ndarray, refit_every: int) -> np.ndarray:
    """Rolling-origin day-ahead forecasts for ``test_days``.

    Every ``refit_every`` days the model is refitted on all target days from
    ``first_train`` up to the day before the refit (expanding window); each
    test day is then forecast from the readings up to the previous day.
    Returns an array of shape ``(len(test_days), 24, n_series[, outputs])``.
    """
    test_days = np.asarray(test_days)
    blocks = []
    for start in range(0, test_days.size, refit_every):
        block = test_days[start:start + refit_every]
        forecaster = model()
        forecaster.fit(design(y, calendar, np.arange(first_train, block[0]), forecaster.scaled))
        target = design(y, calendar, block, forecaster.scaled)
        blocks.append(to_panel(forecaster.predict(target), block.size, y.shape[2]))
    return np.concatenate(blocks)
