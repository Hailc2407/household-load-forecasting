"""Walk-forward day-ahead forecasts for the test period (November and December 2022).

Individual households: baselines, ridge and gradient boosting (one global
model for all 300 households), quantile boosting and empirical quantiles.
Aggregate of the 300 households: the same models fitted to the summed series
(direct) and the sums of the individual forecasts (bottom-up).

Output: reference_results/test_{individual,aggregate,quantiles}.csv,
results/test/forecasts.npz
"""
import common

import numpy as np

from loadcast.metrics import coverage, mean_pinball, point_scores
from loadcast.models import LEVELS, baselines, empirical_quantiles, walk_forward
from loadcast.protocol import CHOSEN, FIRST_TRAIN, REFIT_EVERY, TEST, days_between, forecaster


def forecasts(y, calendar, first, test, level):
    out = baselines(y, test)
    for family, name in CHOSEN[level].items():
        out[family] = walk_forward(y, calendar, forecaster(name, level), first, test, REFIT_EVERY)
    quantiles = walk_forward(y, calendar, forecaster(CHOSEN[level]["boosting"], level, quantiles=True),
                             first, test, REFIT_EVERY)
    return out, quantiles


def quantile_rows(level, y, by_model):
    return [{"level": level, "model": name, "pinball": common.fmt(mean_pinball(y, q, LEVELS)),
             "coverage_80": common.fmt(coverage(y, q[..., 0], q[..., 2])),
             "mean_width_80": common.fmt(float(np.mean(q[..., 2] - q[..., 0])))} for name, q in by_model.items()]


def main() -> None:
    panel, calendar = common.load_panel()
    first = panel.day_index(FIRST_TRAIN)
    test = days_between(panel.days, *TEST)
    y = panel.kwh
    total = y.sum(axis=2, keepdims=True)
    actual, actual_total = y[test], total[test]

    individual, q_individual = forecasts(y, calendar, first, test, "individual")
    individual["boosting median"] = q_individual[..., 1]
    aggregate, q_aggregate = forecasts(total, calendar, first, test, "aggregate")

    per_household = {k: np.abs(actual - f).mean(axis=(0, 1)) for k, f in individual.items()}
    rows = []
    for name, f in individual.items():
        rows.append({"model": name, **{k: common.fmt(v) for k, v in point_scores(actual, f).items()},
                     "skill_vs_average": common.fmt(1 - per_household[name].mean() / per_household["average"].mean()),
                     "share_beating_average": common.fmt(float(np.mean(per_household[name]
                                                                       < per_household["average"])))})
    common.write_csv(common.REFERENCE / "test_individual.csv", rows)
    common.print_table(rows)

    rows = [{"model": f"{name}, direct", **{k: common.fmt(v) for k, v in point_scores(actual_total, f).items()}}
            for name, f in aggregate.items()]
    rows += [{"model": f"{name}, bottom-up",
              **{k: common.fmt(v) for k, v in point_scores(actual_total, f.sum(axis=2, keepdims=True)).items()}}
             for name, f in individual.items() if name in ("ridge", "boosting", "boosting median")]
    common.write_csv(common.REFERENCE / "test_aggregate.csv", rows)
    common.print_table(rows)

    rows = quantile_rows("individual", actual, {"boosting": q_individual,
                                                "empirical": empirical_quantiles(y, test)})
    rows += quantile_rows("aggregate", actual_total, {"boosting": q_aggregate,
                                                      "empirical": empirical_quantiles(total, test)})
    common.write_csv(common.REFERENCE / "test_quantiles.csv", rows)
    common.print_table(rows)

    out = common.output_dir("test")
    np.savez_compressed(out / "forecasts.npz", days=panel.days[test], actual=actual, actual_total=actual_total,
                        q_individual=q_individual, q_aggregate=q_aggregate,
                        **{f"individual/{k}": v for k, v in individual.items()},
                        **{f"aggregate/{k}": v for k, v in aggregate.items()})


if __name__ == "__main__":
    main()
