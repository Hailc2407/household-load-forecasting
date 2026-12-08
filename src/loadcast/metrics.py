"""Point and quantile forecast scores.

All scores pool every (day, hour, series) cell of the arrays they receive.
The pinball loss is that of Koenker and Bassett (1978), doi:10.2307/1913643;
its average over quantile levels approximates the continuous ranked
probability score (Gneiting and Raftery, 2007, doi:10.1198/016214506000001437).
"""
from __future__ import annotations

import numpy as np


def mae(y: np.ndarray, f: np.ndarray) -> float:
    return float(np.mean(np.abs(y - f)))


def rmse(y: np.ndarray, f: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y - f) ** 2)))


def nmae(y: np.ndarray, f: np.ndarray) -> float:
    """sum |y - f| / sum y, the MAE divided by the mean load."""
    return float(np.abs(y - f).sum() / y.sum())


def pinball(y: np.ndarray, q: np.ndarray, level: float) -> float:
    """Mean of max(level (y - q), (level - 1)(y - q))."""
    u = y - q
    return float(np.mean(np.maximum(level * u, (level - 1) * u)))


def mean_pinball(y: np.ndarray, quantiles: np.ndarray, levels) -> float:
    """Pinball loss averaged over the levels; ``quantiles[..., k]`` is the forecast at ``levels[k]``."""
    return float(np.mean([pinball(y, quantiles[..., k], a) for k, a in enumerate(levels)]))


def coverage(y: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> float:
    """Share of observations inside [lower, upper]."""
    return float(np.mean((y >= lower) & (y <= upper)))


def point_scores(y: np.ndarray, f: np.ndarray) -> dict[str, float]:
    return {"MAE": mae(y, f), "RMSE": rmse(y, f), "nMAE": nmae(y, f)}
