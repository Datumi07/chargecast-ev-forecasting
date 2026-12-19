# ChargeCast forecasting protocol

Each prediction estimates recorded session starts for one device on the next day.
The 30-day and 90-day windows control feature history. Training uses all eligible
published labels from February onward unless a shorter training period is specified.

## Data and timing

The [frozen snapshot](../../data/processed/lifecycle_v2_1/FREEZE.json) covers 4,147 device IDs
across 395 days. The loader determines eligibility separately for each forecast date.
Keep missing targets separate from recorded and inferred zeros.

| Stage | Data used | Purpose |
|---|---|---|
| July 1 fit | Labels available by July 1 | Produce July and August forecasts |
| September 1 selection | 42,370 July device-days | Choose settings using validation RMSE |
| September 2 diagnostics | 40,220 August device-days | Inspect labels released after selection |
| September evaluation | 39,512 matched device-days | Compare forecasts from the September 1 refit |

## Implementation

- [Data loader](../../src/model_data_v21.py) checks frozen features and manifests. Use only the manifest predictors and fit preprocessing on training rows.
- [Benchmark](../../src/models/v21/benchmark.py) scores common device and date pairs across windows. Join on `com_id` and `reported_date` and verify the actual counts agree.
- [Alignment](../../src/models/v21/alignment.py) runs Mean-7, Lag-7, Ridge, Poisson, LightGBM and the model variants. Use separate output directories for standalone experiments.
- [Hurdle Ridge](../../src/models/v21/hurdle.py) estimates the probability of a positive count and its conditional mean. Its results are supplemental.
- [Release verification](../../src/models/v21/verify_release.py) checks saved predictions against the frozen inputs.

## Interpretation

Report coverage alongside RMSE, MAE and signed bias. Busy days have four or more
actual starts. Underprediction means a forecast below the actual count. A missed
busy-day alert requires a forecast below four.

See the [reproduction commands](../../README.md#reproduce-the-results),
[experiment decisions](alignment.md), [published comparison](../../reports/benchmark_v21/released/)
and [research findings](../../reports/benchmark_v21/released/analysis/research_findings.md).
The [earlier LightGBM run](lightgbm.md) documents the original tuning protocol.
