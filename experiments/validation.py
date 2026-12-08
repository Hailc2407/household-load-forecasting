"""Model selection on the validation period (September and October 2022).

Every candidate of loadcast.protocol is fitted once on the target days from
30 January to 31 August and forecasts each validation day from the readings
up to the day before. The settings in protocol.CHOSEN are those with the
lowest normalised MAE.

Output: reference_results/validation.csv
"""
import common

import numpy as np

from loadcast.features import design, to_panel
from loadcast.metrics import point_scores
from loadcast.models import baselines
from loadcast.protocol import CANDIDATES, FIRST_TRAIN, VALIDATION, days_between, forecaster


def main() -> None:
    panel, calendar = common.load_panel()
    valid = days_between(panel.days, *VALIDATION)
    train = np.arange(panel.day_index(FIRST_TRAIN), valid[0])
    rows = []
    for level, y in (("individual", panel.kwh), ("aggregate", panel.kwh.sum(axis=2, keepdims=True))):
        forecasts = baselines(y, valid)
        for name in CANDIDATES:
            model = forecaster(name, level)()
            model.fit(design(y, calendar, train, model.scaled))
            forecasts[name] = to_panel(model.predict(design(y, calendar, valid, model.scaled)), valid.size, y.shape[2])
        for name, f in forecasts.items():
            scores = point_scores(y[valid], f)
            rows.append({"level": level, "model": name, **{k: common.fmt(v) for k, v in scores.items()}})
    common.write_csv(common.REFERENCE / "validation.csv", rows)
    common.print_table(rows)


if __name__ == "__main__":
    main()
