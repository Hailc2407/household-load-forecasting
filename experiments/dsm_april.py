"""Forecasts for the 20 weekdays of April 2022 used in Example 4.3 of the demand-side management paper.

The models of loadcast.protocol.CHOSEN are fitted once on the target days
from 30 January to 31 March 2022, and each April weekday except Easter Monday
(18 April) is forecast from the readings up to the previous day. Scores are
given over all hours and over the evening hours 17:00-21:00.

Output: reference_results/dsm_april.csv
"""
import common

from loadcast.metrics import nmae
from loadcast.models import baselines, walk_forward
from loadcast.protocol import CHOSEN, FIRST_TRAIN, dsm_days, forecaster

EVENING = slice(17, 21)


def main() -> None:
    panel, calendar = common.load_panel()
    days = dsm_days(panel.days, calendar.weekday)
    first = panel.day_index(FIRST_TRAIN)
    total = panel.kwh.sum(axis=2, keepdims=True)
    individual, aggregate = baselines(panel.kwh, days), baselines(total, days)
    for family in ("ridge", "boosting"):
        individual[family] = walk_forward(panel.kwh, calendar, forecaster(CHOSEN["individual"][family], "individual"),
                                          first, days, days.size)
        aggregate[family] = walk_forward(total, calendar, forecaster(CHOSEN["aggregate"][family], "aggregate"),
                                         first, days, days.size)
    y, y_total = panel.kwh[days], total[days]
    rows = []
    for name in individual:
        bottom_up = individual[name].sum(axis=2, keepdims=True)
        rows.append({
            "model": name,
            "individual_nMAE": common.fmt(nmae(y, individual[name])),
            "aggregate_direct_nMAE": common.fmt(nmae(y_total, aggregate[name])),
            "aggregate_bottom_up_nMAE": common.fmt(nmae(y_total, bottom_up)),
            "aggregate_direct_nMAE_17_21": common.fmt(nmae(y_total[:, EVENING], aggregate[name][:, EVENING])),
        })
    common.write_csv(common.REFERENCE / "dsm_april.csv", rows)
    print(f"{days.size} days: {panel.days[days][0]} .. {panel.days[days][-1]}")
    common.print_table(rows)


if __name__ == "__main__":
    main()
