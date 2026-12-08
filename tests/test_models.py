import numpy as np
import pandas as pd
from reference import reference_table

from loadcast.features import HISTORY, Calendar
from loadcast.models import Forecaster, baselines, boosting, empirical_quantiles, ridge, walk_forward
from loadcast.protocol import CANDIDATES, CHOSEN

DAYS = np.array([str(d.date()) for d in pd.date_range("2022-01-02", periods=70)])


def periodic_panel():
    hour = np.sin(np.linspace(0, 2 * np.pi, 24, endpoint=False))
    week = 1 + 0.3 * (np.arange(70) % 7 >= 5)
    scale = np.array([0.5, 1.0, 2.0])
    return (1.5 + hour)[None, :, None] * week[:, None, None] * scale[None, None, :]


def test_baselines():
    y = np.arange(20 * 24 * 2, dtype=float).reshape(20, 24, 2)
    b = baselines(y, np.array([10, 11]))
    assert np.array_equal(b["persistence"], y[[9, 10]])
    assert np.array_equal(b["weekly"], y[[3, 4]])
    assert np.array_equal(b["average"], 0.5 * (y[[9, 10]] + y[[3, 4]]))


def test_empirical_quantiles():
    y = np.random.default_rng(0).random((40, 24, 2))
    q = empirical_quantiles(y, np.array([30, 35]))
    assert q.shape == (2, 24, 2, 3)
    assert np.allclose(q[1, 5, 1], np.quantile(y[35 - HISTORY:35, 5, 1], (0.1, 0.5, 0.9)))


def test_walk_forward_recovers_periodic_load():
    y = periodic_panel()
    cal = Calendar.from_days(DAYS)
    test = np.arange(56, 70)
    for make in ([lambda: [ridge(1e-6)]], [lambda: [boosting(max_iter=50)]]):
        f = walk_forward(y, cal, lambda: Forecaster(make[0]), HISTORY, test, 7)
        assert f.shape == (14, 24, 3)
        assert np.abs(f - y[test]).max() < 1e-2 * y.max()


def test_quantile_forecasts_are_sorted():
    y = periodic_panel() * np.random.default_rng(2).gamma(4.0, 0.25, size=(70, 24, 3))
    q = walk_forward(y, Calendar.from_days(DAYS),
                     lambda: Forecaster(lambda: [boosting(a, max_iter=30) for a in (0.1, 0.5, 0.9)]),
                     HISTORY, np.arange(63, 70), 7)
    assert q.shape == (7, 24, 3, 3)
    assert (np.diff(q, axis=-1) >= 0).all()


def test_chosen_settings_minimise_validation_error():
    rows = reference_table("validation.csv")
    for level, chosen in CHOSEN.items():
        for family, name in chosen.items():
            scores = {r["model"]: float(r["nMAE"]) for r in rows
                      if r["level"] == level and CANDIDATES.get(r["model"], ("",))[0] == family}
            assert min(scores, key=scores.get) == name
