# Group B · Shared LightGBM V2.1

> **Historical Group B run.** The tables below used all July and August labels. August labels became available after the September 1 fit. The [corrected benchmark](../../reports/benchmark_v21/released/README.md) uses only published validation labels and the three configurations in alignment.py. The standalone module retains the original four configurations. Running it now applies the corrected cutoff and will not reproduce these historical validation scores.

The model estimates next-day recorded session starts per device. One regressor
shares patterns across devices for each feature window. The 30 and 90 days
describe predictor history. Both fits use all eligible published training rows.

Use the frozen loader's manifest (calendar, lagged counts, coverage, lifecycle
and fault history). Keep native NaNs and missing indicators without scaling.
Missing targets stay unknown. LightGBM can split on a lag differently depending
on the weekday or history coverage. Such splits describe associations.

LightGBM 4.7.0 uses L2 regression, seed 42 and four CPU threads. The four
configurations in lightgbm.py vary leaves, learning rate, trees and minimum
child samples. Compare validation RMSE on matched device-days from July and
August 2026 after fitting at July 1. Lock each window's winner before the
September 1 refit. Only use labels ready at each origin. No early stopping.
The runner clips negative predictions to zero and preserves fractional counts.
Use matched RMSE, MAE, bias and RMSE for actual counts >= 4 alongside coverage.
Inspect predictions without labels separately. Do not infer inactivity from gaps.

## Reproduction

Use Python 3.12, requirements-full.txt and the frozen Git LFS inputs on v2.

    python scripts/run_ci_tests.py
    python -m src.models.v21.lightgbm --output outputs/group_b

The run used the audited loader and shared runner at commit 286c130.
The grid was fixed before an earlier exploratory run with a provisional
loader and stayed unchanged. Only the audited run is included here.
Codex assisted with implementation, tests, execution and documentation.

## Daily feed, baseline targets

Scores use the same 82,590 validation and 39,512 September device-days
as Ridge, Lag-7 and Mean-7. Actuals and matched keys were checked against
all three exports. Local CI passed 50 tests and skipped two legacy UI/replay
checks. The [original predictions and metrics](https://github.com/Datumi07/chargecast-ev-forecasting/tree/faf965d641c1683a78fa7eeb510acaf64a5c0455/reports/benchmark_v21/lightgbm/) remain available at the archived revision.

| History | Validation RMSE | Test RMSE | Test MAE | Bias | Busy RMSE |
| --- | ---: | ---: | ---: | ---: | ---: |
| 30 days | 1.1732 | 1.1471 | 0.7891 | +0.0189 | 2.5722 |
| 90 days | 1.1689 | 1.1414 | 0.7811 | -0.0057 | 2.5801 |

Both winners use 200 trees. The 30-day fit uses 15 leaves, learning rate
0.1 and 30 minimum child samples. The 90-day fit uses 31, 0.05 and 100.
The 90-day model has the lowest validation RMSE. Both models underpredict
over 82% of the 3,585 busy test days, so peak demand remains a limitation.

Of 124,410 September candidates, the audited loader returned 44,800 and
49,399 history-eligible forecasts respectively. Of those, 39,512 and
39,920 have eligible labels. No fallback is applied to the remaining
79,610 and 75,011 candidates without sufficient history.
