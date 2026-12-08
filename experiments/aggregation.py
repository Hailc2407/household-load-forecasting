"""Aggregation effect: error of the summed load against the number of households.

For each size k, 200 random subsets of k households are drawn (seed 0; one
subset for k = 300). For each subset the measured loads and the individual
forecasts of experiments/forecast_test_period.py are summed, and the normalised MAE
of the sum over the test period is computed.

Output: reference_results/aggregation.csv, docs/aggregation.png
"""
import common

import numpy as np

from loadcast.metrics import nmae
from loadcast.plotting import aggregation_figure

SIZES = np.array([1, 2, 5, 10, 20, 50, 100, 200, 300])
SUBSETS = 200
MODELS = ("boosting", "boosting median", "ridge", "weekly", "persistence", "average")
DIRECT = ("boosting", "ridge")


def main() -> None:
    with np.load(common.RESULTS / "test" / "forecasts.npz") as f:
        actual = f["actual"]
        individual = {m: f[f"individual/{m}"] for m in MODELS}
        direct = {m: nmae(f["actual_total"], f[f"aggregate/{m}"]) for m in DIRECT}
    n = actual.shape[2]
    rng = np.random.default_rng(0)
    rows, curves = [], {m: np.empty((SIZES.size, 3)) for m in MODELS}
    for i, k in enumerate(SIZES):
        subsets = [np.arange(n)] if k == n else [rng.choice(n, k, replace=False) for _ in range(SUBSETS)]
        for m in MODELS:
            errors = [nmae(actual[..., s].sum(axis=2), individual[m][..., s].sum(axis=2)) for s in subsets]
            curves[m][i] = np.quantile(errors, [0.1, 0.5, 0.9])
            rows.append({"households": int(k), "model": m, "subsets": len(subsets),
                         **{f"nMAE_{p}": common.fmt(v) for p, v in zip(("q10", "median", "q90"), curves[m][i])}})
    for m, v in direct.items():
        rows.append({"households": n, "model": f"{m}, direct", "subsets": 1,
                     "nMAE_q10": common.fmt(v), "nMAE_median": common.fmt(v), "nMAE_q90": common.fmt(v)})
    common.write_csv(common.REFERENCE / "aggregation.csv", rows)
    common.print_table(rows)
    common.DOCS.mkdir(exist_ok=True)
    shown = ("boosting", "boosting median", "ridge", "weekly", "persistence")
    aggregation_figure(SIZES, {m: curves[m] for m in shown}, direct, common.DOCS / "aggregation.png")


if __name__ == "__main__":
    main()
