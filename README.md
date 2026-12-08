# Day-ahead forecasting of household electricity consumption

Day-ahead hourly forecasts of electricity consumption for 300 Belgian households and for their sum, from public smart-meter data.

## Question

How accurately can the hourly consumption of the next day be forecast for a single household, and for the sum of many households? Which features and models help, compared with naive baselines? How quickly does the relative error fall as households are aggregated? The data are the 300 households labelled `standard` in the Fluvius smart-meter files of the MODERATE dataset. Example 4.3 of N. T. T. Thuy and L. C. Hai, *A relaxed golden-ratio extragradient method for variational inequalities beyond monotonicity* (code: [relaxed-golden-ratio-extragradient](https://github.com/Hailc2407/relaxed-golden-ratio-extragradient)), uses the same households for a demand-side management game. There, the household profiles are taken as known; this repository measures how well they can be forecast.

## Installation

Python 3.11 or later.

```sh
python -m venv .venv
source .venv/bin/activate
pip install -e ".[test,lint]"
```

If the download fails with a certificate error (the python.org build of Python on macOS ships without root certificates), run its `Install Certificates.command` or set `SSL_CERT_FILE=/etc/ssl/cert.pem`.

## Reproducing the results

Run the scripts from the repository root, in the order listed. Outputs are written to `results/`, `reference_results/` and `docs/`.

| Result | Command | Output |
|---|---|---|
| Data: download (about 89 MB), checksums, panel | `python experiments/data.py` | `data/` |
| Model selection on September-October | `python experiments/validation.py` | `reference_results/validation.csv` |
| Test-period forecasts and scores (Tables 1-3) | `python experiments/forecast_test_period.py` | `reference_results/test_*.csv`, `results/test/forecasts.npz` |
| Aggregation effect (Figure 1) | `python experiments/aggregation.py` | `reference_results/aggregation.csv`, `docs/aggregation.png` |
| Forecast week with quantile band (Figure 2) | `python experiments/week_figure.py` | `docs/aggregate_week.png` |
| The 20 April 2022 weekdays of the demand-side management example (Table 4) | `python experiments/dsm_april.py` | `reference_results/dsm_april.csv` |

All scripts together take about 6 minutes on an Apple M1 (one thread), including the download; `forecast_test_period.py` takes about 3.5 minutes of that. `pytest` takes about 10 seconds. It checks the data handling, metrics and models on synthetic data. It also reruns the validation and test computations for the baselines, the ridge models and all aggregate-level models, and compares them with `reference_results/`. It does not refit the household-level gradient boosting models, which take minutes. The data-dependent tests are skipped until `experiments/data.py` has been run.

## Set-up

- **Forecast target.** For each day `d` and each household (or the sum), the 24 hourly readings of day `d` in local time (Europe/Brussels). Forecasts use all readings up to 24:00 of day `d - 1` and the calendar of day `d`. This is the usual idealised day-ahead set-up; in operation, meter readings arrive with a delay and the forecast would have to be issued earlier.
- **Split.** Target days run from 30 January 2022, the first day with 28 days of history.
  - Training: 30 January to 31 August.
  - Validation: 1 September to 31 October, used to choose the settings of each model family.
  - Test: 1 November to 31 December (61 days, 1464 hours).
- **Test-period evaluation.** The test period is evaluated walk-forward (rolling origin). Every 28 days the models are refitted on all earlier days (expanding window), and every test day is forecast from the readings up to the day before.
- **Features.**
  - Calendar: hour, weekday, a Belgian public holiday flag for day `d` and for day `d - 1` (from the `holidays` package).
  - Load: the same hour 1, 2, 7 and 14 days earlier; the mean of the same hour over the last 7 days; the mean of day `d - 1`; the mean of the last 7 days; the last reading (23:00 of day `d - 1`); the mean of the last 28 days (`level28`).
  - In the "scaled" variants, the target and the load features are divided by `level28`. This lets a single model serve households whose consumption differs by a factor of 20.
- **Models.**
  - Baselines: persistence (same hour of the previous day), weekly seasonal naive (same hour one week earlier), and their average.
  - Ridge regression (one-hot hour and weekday).
  - Gradient boosting with scikit-learn's `HistGradientBoostingRegressor`, squared loss. For households this is one global model for all 300, fitted on 400 000 rows drawn at random from the training window (seed 0).
  - Quantile gradient boosting at levels 0.1, 0.5 and 0.9, with the quantiles sorted row by row.
  - An empirical-quantile baseline: the quantiles of the same hour over the previous 28 days.
- **Aggregate forecasts.** Forecasts for the sum of the 300 households are made in two ways:
  - *direct*: the same models fitted to the summed series;
  - *bottom-up*: the sum of the household forecasts.
- **Scores.** Pooled over all hours, plus all households where applicable:
  - MAE and RMSE in kWh;
  - normalised MAE, nMAE = sum |y - f| / sum y;
  - pinball loss averaged over the three levels;
  - coverage of the 10-90% interval.

## Main results

Test period 1 November to 31 December 2022. In the first table, the last column is the share of the 300 households whose MAE is lower than that of the average baseline.

**Table 1. Individual households** (300 households x 1464 hours)

| Model | MAE (kWh) | RMSE (kWh) | nMAE | Households beating the average baseline |
|---|---|---|---|---|
| Persistence | 0.228 | 0.473 | 62.5% | 7% |
| Weekly seasonal naive | 0.228 | 0.466 | 62.5% | 3% |
| Average of the two | 0.205 | 0.403 | 56.1% | - |
| Ridge | 0.188 | 0.353 | 51.6% | 88% |
| Gradient boosting | 0.181 | 0.350 | 49.6% | 96% |
| Gradient boosting, median (q = 0.5) | 0.167 | 0.372 | 45.7% | 99% |

**Table 2. Sum of the 300 households** (1464 hours, mean load 109.5 kWh per hour)

| Model | nMAE, direct | nMAE, bottom-up |
|---|---|---|
| Persistence | 9.88% | 9.88% |
| Weekly seasonal naive | 8.67% | 8.67% |
| Average of the two | 7.59% | 7.59% |
| Ridge | 6.83% | 8.41% |
| Gradient boosting | 6.86% | 7.18% |
| Gradient boosting, median (q = 0.5) | - | 26.39% |

**Table 3. Quantile forecasts** (10%, 50%, 90%)

| Level | Model | Mean pinball loss (kWh) | Coverage of the 10-90% interval |
|---|---|---|---|
| Household | Quantile boosting | 0.0574 | 78.6% |
| Household | Empirical quantiles, last 28 days | 0.0598 | 73.1% |
| Aggregate | Quantile boosting | 2.53 | 68.1% |
| Aggregate | Empirical quantiles, last 28 days | 3.86 | 69.3% |

**Table 4. The 20 weekdays of April 2022** (Example 4.3 of the demand-side management paper; models fitted on 30 January to 31 March)

| Model | Household nMAE | Aggregate nMAE, direct | Aggregate nMAE, bottom-up |
|---|---|---|---|
| Persistence | 60.0% | 8.70% | 8.70% |
| Weekly seasonal naive | 61.1% | 8.70% | 8.70% |
| Average of the two | 54.4% | 7.03% | 7.03% |
| Ridge | 50.2% | 7.07% | 7.41% |
| Gradient boosting | 48.0% | 6.94% | 6.15% |

![Aggregation effect](docs/aggregation.png)

*Figure 1. Normalised MAE of the summed load against the number of households in the sum. For each size, 200 random subsets are drawn; the lines are the median over subsets, and the band is the 10-90% range for gradient boosting. Stars: models fitted directly to the sum of all 300 households.*

![Aggregate forecast week](docs/aggregate_week.png)

*Figure 2. Sum of the 300 households, 7 to 13 November 2022: measured load, ridge point forecast, and median and 10-90% band of quantile boosting. 11 November (Armistice Day) is a public holiday.*

### What the numbers say

- **Single households are hard to forecast.** The best point model still has an MAE of about half the mean consumption (nMAE 49.6%). Gradient boosting improves the MAE by 11.6% over the average of persistence and weekly naive, and by 21% over each of them alone. That gain is consistent, since 96% of households are better off, but modest. Most of the hour-to-hour variation of a single home (when the kettle, oven or washing machine runs) is not predictable from past load and the calendar.
- **Aggregation is what makes the load predictable.** The relative error of the summed forecast falls from about 50% for one household to 22% for 10, 12% for 50, 9% for 100 and 7% for 300 (Figure 1). The fall is slower than the 1/sqrt(k) rate of independent errors: a factor of 2.3 from 1 to 10 households (1/sqrt(k) would give 3.2) and 1.3 from 100 to 300 (1.7). Errors common to all households, presumably from weather, holidays and school vacations, do not average out.
- **On the aggregate, the two learned models tie.** Ridge and gradient boosting fitted to the sum give 6.8-6.9% nMAE against 7.6% for the best baseline, a 10% improvement. Bottom-up gradient boosting comes close (7.2%), and bottom-up ridge is worse (8.4%).
- **For households, the median beats the mean model on MAE but fails when summed.** The median (q = 0.5) model has the lowest household MAE, since the median minimises the absolute error. Its sum, however, underestimates the aggregate by about a quarter (26% nMAE in Table 2, the flat curve in Figure 1). Household load is right-skewed, so medians add up to much less than the mean. For a forecast that will be aggregated, the squared-loss (mean) model is the right one.
- **Calibration differs by level.** The household quantile intervals are close to nominal (78.6% coverage for a nominal 80%). The aggregate intervals are too narrow (68%): the aggregate model is trained on only one series, and November-December holds conditions it has not seen. The holiday on 11 November is a visible example in Figure 2. Training covered only eight public holidays, and between 09:00 and 18:00 the load of that Friday is underestimated by 11-23% (ridge) and 14-29% (median of quantile boosting).
- **The April 2022 days of the demand-side management example** have the same pattern with only two months of training data (Table 4). The direct aggregate models barely beat the average baseline (6.9-7.1% against 7.0%). Bottom-up gradient boosting does best (6.2%), because it pools 300 households' worth of training rows.

## Reproducibility

Tested with Python 3.13.1, NumPy 2.5.5, scikit-learn 1.9.1, matplotlib 3.11.2 and holidays 0.110, once with pandas 2.3.3 and once with pandas 3.1.2, on an Apple M1 (macOS). The two runs gave identical files in `reference_results/` and identical figures.

- **Determinism.** The experiment scripts set `OMP_NUM_THREADS=1` and the other BLAS thread variables to 1 before importing NumPy (`experiments/common.py`); the tests do the same (`tests/conftest.py`). Gradient boosting runs with `random_state=0` and without early stopping, and row subsampling uses `numpy.random.default_rng(0)`. Reruns on the same machine give the same numbers to all printed digits. The tests compare with `reference_results/` to the six printed decimals.
- **pandas versions.** The panel is identical bit for bit (SHA-256 below) under pandas 2.3.3 and 3.1.2. The default CSV parser of pandas 2 is not correctly rounded, so under pandas 2 the file is read with `float_precision="round_trip"`; see the docstring of `src/loadcast/data.py`.

## Data

The data are the files `fluvius_wide_format.csv` and `fluvius_indicators.csv` of the MODERATE training dataset: P. Mascherbauer and D. Harringer, Zenodo, [doi:10.5281/zenodo.20525554](https://doi.org/10.5281/zenodo.20525554), licence CC BY 4.0. `experiments/data.py` downloads them and checks their checksums. The data are not redistributed here.

| File | MD5 |
|---|---|
| `fluvius_wide_format.csv` | `de0b994d06db7030082d965dc0e9d6db` |
| `fluvius_indicators.csv` | `c8b75c3ef5a8163a50892597abe84c96` |

**What the files contain.**
- **Coverage.** Hourly readings in kWh for 1300 households, 1 January to 31 December 2022 (UTC), with no missing values and no negative readings.
- **Labels.** `standard` 300, `PV` 300, `heat pump+PV` 300, `EV+PV` 300, `EV` 100.
- **The 300 standard households.**
  - Annual consumption: 444 to 9692 kWh, median 2655 kWh.
  - Five of them have runs of zero readings of two days or more, the longest 827 hours (household 598); they are kept.
  - About 8000 of their readings have six decimals instead of the usual three, typically 24 consecutive values of one household, which suggests estimated days; they are used as given.

**The panel** `data/fluvius_standard_2022.npz` has shape 364 days x 24 hours x 300 households, local days 2 January to 31 December 2022. Its construction:
- The partial local days at both ends of the file are dropped.
- On 27 March (23 hours) the missing 02:00 value is the mean of 01:00 and 03:00.
- On 30 October (25 hours) the two 02:00 readings are averaged.
- SHA-256 of the panel array (float64, little-endian): `9a38d5655b0af9e1d4370bd645e48e60f2bf6ba4000f03b413083fe564a5cdea`.

Belgian public holidays are taken from the `holidays` package (`holidays.Belgium`). For 2022 these are the twelve national holidays; `tests/test_features.py` lists them.

## Methods and references

| Component | Where | Reference |
|---|---|---|
| Ridge regression | `loadcast.models.ridge` | Hoerl and Kennard, Technometrics 12(1), 55-67 (1970), [doi:10.1080/00401706.1970.10488634](https://doi.org/10.1080/00401706.1970.10488634) |
| Gradient boosting | `loadcast.models.boosting` | Friedman, Ann. Statist. 29(5), 1189-1232 (2001), [doi:10.1214/aos/1013203451](https://doi.org/10.1214/aos/1013203451); implementation `sklearn.ensemble.HistGradientBoostingRegressor` |
| Quantile loss (pinball loss) | `loadcast.metrics.pinball` | Koenker and Bassett, Econometrica 46(1), 33-50 (1978), [doi:10.2307/1913643](https://doi.org/10.2307/1913643) |
| Proper scoring of quantile forecasts | `loadcast.metrics.mean_pinball` | Gneiting and Raftery, J. Amer. Statist. Assoc. 102(477), 359-378 (2007), [doi:10.1198/016214506000001437](https://doi.org/10.1198/016214506000001437) |
| Sorting of crossing quantiles | `loadcast.models.Forecaster` | Chernozhukov, Fernandez-Val and Galichon, Econometrica 78(3), 1093-1125 (2010), [doi:10.3982/ECTA7880](https://doi.org/10.3982/ECTA7880) |
| Rolling-origin evaluation | `loadcast.models.walk_forward` | Tashman, Int. J. Forecast. 16(4), 437-450 (2000), [doi:10.1016/S0169-2070(00)00065-0](https://doi.org/10.1016/S0169-2070(00)00065-0) |
| Probabilistic load forecasting, background | | Hong and Fan, Int. J. Forecast. 32(3), 914-938 (2016), [doi:10.1016/j.ijforecast.2015.11.011](https://doi.org/10.1016/j.ijforecast.2015.11.011) |

The candidate settings and the ones chosen on the validation period are in `src/loadcast/protocol.py`; `tests/test_models.py` checks that the chosen ones have the lowest validation nMAE in `reference_results/validation.csv`.

**Not included.**
- No weather data: none is part of the dataset, and temperature would mainly help the aggregate.
- No household-specific models.
- No deep learning.

## Layout

```
src/loadcast/
    data.py          download, checksums, local-time panel
    features.py      day-ahead features, Belgian holidays
    models.py        baselines, ridge, gradient boosting, walk-forward loop
    metrics.py       MAE, RMSE, nMAE, pinball loss, coverage
    protocol.py      split, candidate and chosen settings
    plotting.py      figure style
experiments/         one script per table or figure group
reference_results/   the numbers reported above
docs/                the two figures
tests/
```

## License

MIT; see `LICENSE`.
