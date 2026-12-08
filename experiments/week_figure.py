"""Day-ahead forecasts of the aggregate load for the test week 7-13 November 2022.

Reads results/test/forecasts.npz written by experiments/forecast_test_period.py.

Output: docs/aggregate_week.png
"""
import common

from datetime import date

import numpy as np

from loadcast.plotting import quantile_week_figure
from loadcast.protocol import days_between

WEEK = ("2022-11-07", "2022-11-13")


def main() -> None:
    with np.load(common.RESULTS / "test" / "forecasts.npz") as f:
        days, actual, quantiles, ridge = f["days"], f["actual_total"], f["q_aggregate"], f["aggregate/ridge"]
    week = days_between(days, *WEEK)
    labels = [date.fromisoformat(str(d)).strftime("%a %d %b") for d in days[week]]
    common.DOCS.mkdir(exist_ok=True)
    quantile_week_figure(np.arange(24 * week.size), actual[week, :, 0].reshape(-1),
                         quantiles[week, :, 0].reshape(-1, quantiles.shape[-1]), ridge[week, :, 0].reshape(-1),
                         labels, "Aggregate of the 300 households, day-ahead forecasts (11 November is a holiday)",
                         common.DOCS / "aggregate_week.png")


if __name__ == "__main__":
    main()
