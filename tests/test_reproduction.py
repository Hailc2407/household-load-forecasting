"""Rerun the cheap parts of the experiments and compare with reference_results/.

The individual-household boosting models (several minutes) are not refitted;
everything else that enters the reference tables is.
"""
import numpy as np
import pytest
from reference import PANEL, close, reference_table, requires_panel

from loadcast.features import design, to_panel
from loadcast.metrics import coverage, mean_pinball, nmae, point_scores
from loadcast.models import LEVELS, baselines, empirical_quantiles, walk_forward
from loadcast.protocol import (CANDIDATES, CHOSEN, FIRST_TRAIN, REFIT_EVERY, TEST, VALIDATION, days_between,
                               dsm_days, forecaster)

pytestmark = requires_panel


@pytest.fixture(scope="module")
def data():
    from loadcast.data import Panel
    from loadcast.features import Calendar
    panel = Panel.load(PANEL)
    return panel, Calendar.from_days(panel.days), panel.kwh.sum(axis=2, keepdims=True)


def assert_row(row, scores):
    for key, value in scores.items():
        assert close(value, row[key]), (row, key, value)


def test_panel_checksum(data):
    from loadcast.data import PANEL_SHA256
    panel = data[0]
    assert panel.kwh.shape == (364, 24, 300) and panel.sha256() == PANEL_SHA256


def test_validation(data):
    panel, calendar, total = data
    valid = days_between(panel.days, *VALIDATION)
    train = np.arange(panel.day_index(FIRST_TRAIN), valid[0])
    rows = {(r["level"], r["model"]): r for r in reference_table("validation.csv")}
    for level, y in (("individual", panel.kwh), ("aggregate", total)):
        forecasts = baselines(y, valid)
        names = [n for n in CANDIDATES if level == "aggregate" or CANDIDATES[n][0] == "ridge"]
        for name in names:
            model = forecaster(name, level)()
            model.fit(design(y, calendar, train, model.scaled))
            forecasts[name] = to_panel(model.predict(design(y, calendar, valid, model.scaled)), valid.size, y.shape[2])
        for name, f in forecasts.items():
            assert_row(rows[level, name], point_scores(y[valid], f))


def test_test_period_aggregate_and_baselines(data):
    panel, calendar, total = data
    test = days_between(panel.days, *TEST)
    first = panel.day_index(FIRST_TRAIN)
    individual = {r["model"]: r for r in reference_table("test_individual.csv")}
    for name, f in baselines(panel.kwh, test).items():
        assert_row(individual[name], point_scores(panel.kwh[test], f))
    aggregate = {r["model"]: r for r in reference_table("test_aggregate.csv")}
    forecasts = baselines(total, test)
    for family, name in CHOSEN["aggregate"].items():
        forecasts[family] = walk_forward(total, calendar, forecaster(name, "aggregate"), first, test, REFIT_EVERY)
    for name, f in forecasts.items():
        assert_row(aggregate[f"{name}, direct"], point_scores(total[test], f))
    quantiles = {(r["level"], r["model"]): r for r in reference_table("test_quantiles.csv")}
    q = {("aggregate", "boosting"): walk_forward(total, calendar, forecaster(CHOSEN["aggregate"]["boosting"],
                                                                             "aggregate", quantiles=True),
                                                 first, test, REFIT_EVERY),
         ("aggregate", "empirical"): empirical_quantiles(total, test),
         ("individual", "empirical"): empirical_quantiles(panel.kwh, test)}
    for key, value in q.items():
        y = total[test] if key[0] == "aggregate" else panel.kwh[test]
        assert_row(quantiles[key], {"pinball": mean_pinball(y, value, LEVELS),
                                    "coverage_80": coverage(y, value[..., 0], value[..., 2])})


def test_dsm_april_aggregate(data):
    panel, calendar, total = data
    days = dsm_days(panel.days, calendar.weekday)
    assert days.size == 20 and "2022-04-05" in panel.days[days]
    rows = {r["model"]: r for r in reference_table("dsm_april.csv")}
    forecasts = baselines(total, days)
    for family, name in CHOSEN["aggregate"].items():
        forecasts[family] = walk_forward(total, calendar, forecaster(name, "aggregate"),
                                         panel.day_index(FIRST_TRAIN), days, days.size)
    for name, f in forecasts.items():
        assert_row(rows[name], {"aggregate_direct_nMAE": nmae(total[days], f)})
