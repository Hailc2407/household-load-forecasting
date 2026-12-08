import numpy as np
import pandas as pd
import pytest

from loadcast.data import to_local_days
from loadcast.features import FEATURES, HISTORY, Calendar, belgian_holidays, design, to_panel

DAYS = np.array([str(d.date()) for d in pd.date_range("2022-01-02", periods=60)])


@pytest.fixture
def panel():
    return np.random.default_rng(1).gamma(2.0, 0.2, size=(60, 24, 3))


def test_belgian_holidays_2022():
    assert belgian_holidays(2022) == {
        "2022-01-01", "2022-04-17", "2022-04-18", "2022-05-01", "2022-05-26", "2022-06-05", "2022-06-06",
        "2022-07-21", "2022-08-15", "2022-11-01", "2022-11-11", "2022-12-25"}


def test_calendar():
    cal = Calendar.from_days(np.array(["2022-04-17", "2022-04-18", "2022-04-19"]))
    assert cal.weekday.tolist() == [6, 0, 1]
    assert cal.holiday.tolist() == [1.0, 1.0, 0.0]


@pytest.mark.parametrize("scaled", [False, True])
def test_design_lags(panel, scaled):
    days = np.arange(HISTORY, 40)
    d = design(panel, Calendar.from_days(DAYS), days, scaled)
    assert d.X.shape == (days.size * 24 * 3, len(FEATURES))
    col = {name: d.X[:, i] for i, name in enumerate(FEATURES)}
    for lag in (1, 2, 7, 14):
        assert np.allclose(col[f"lag{lag}"] * d.level, panel[d.day - lag, d.hour, d.series])
    assert np.allclose(d.y * d.level, panel[d.day, d.hour, d.series])
    assert np.allclose(col["last"] * d.level, panel[d.day - 1, 23, d.series])
    level = np.array([panel[t - HISTORY:t, :, s].mean() for t, s in zip(d.day, d.series)])
    assert np.allclose(col["level28"], level)
    assert np.allclose(to_panel(d.y * d.level, days.size, 3), panel[days])


def test_design_uses_only_the_past(panel):
    cal = Calendar.from_days(DAYS)
    changed = panel.copy()
    changed[35:] += 5.0
    assert np.array_equal(design(panel, cal, np.array([35])).X, design(changed, cal, np.array([35])).X)


def test_local_days_daylight_saving():
    utc = pd.date_range("2022-03-26 23:00", "2022-03-28 21:00", freq="h", tz="UTC")
    values = np.arange(utc.size, dtype=float)[:, None]
    days, block = to_local_days(utc.tz_convert("Europe/Brussels"), values)
    assert days == ["2022-03-27", "2022-03-28"]
    assert block[0, :, 0].tolist() == [0, 1, 1.5] + list(range(2, 23))
    utc = pd.date_range("2022-10-29 22:00", "2022-10-31 22:00", freq="h", tz="UTC")
    days, block = to_local_days(utc.tz_convert("Europe/Brussels"), np.arange(utc.size, dtype=float)[:, None])
    assert days == ["2022-10-30", "2022-10-31"]
    assert block[0, :, 0].tolist() == [0, 1, 2.5] + list(range(4, 25))
