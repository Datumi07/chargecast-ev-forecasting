# ChargeCast — Next-day EV charging session forecasts

DATA2010 · VinUniversity

> **V2 review branch:** the frozen V2.1 dataset and four-model benchmark are planned, not yet integrated or evaluated in this branch. See the [AI-assisted brainstorming and review plan](docs/v2_review_plan.md). All results and runnable instructions below still refer to V1.

Predict recorded session starts for each ChargePlace Scotland charging device on the next day. The cleaned panel contains 1,678 devices across September 2025–September 2026. Main experiments evaluate July–August validation and September test forecasts in 2026.

## Quick start

[Read the report](reports/report.pdf) · [View the nine figures](reports/figures) · [Compare scores](reports/comparison/metrics.csv) · [Understand the data](data/README.md)

Use Python 3.12. Run these commands from the repository root.

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The app replays saved forecasts by device and date. Select **Network** for matched device counts, MAE and RMSE by model, and the busiest devices in a date range. The PDF covers the full published evaluation.

![Network overview with matched device counts and model errors](docs/network.png)

For Streamlit Community Cloud, select `main`, `app.py` and Python 3.12. The root requirements install only the dashboard dependencies.

Before running tests, notebooks or the reproduction commands below, install the full environment with `python -m pip install -r requirements-full.txt`.

## Reproduce the analysis

| Command | Starting point |
|---|---|
| `python reproduce.py` | Saved forecasts. Regenerate metrics, nine PNGs and the Markdown and PDF reports. |
| `python reproduce.py --refit` | Daily panel. Rebuild features, train the three main models and score both baselines. |
| `python reproduce.py --raw data/raw` | Original workbooks. Rebuild the panel first, then refit. |
| `python -m unittest discover -s tests` | Run checks, including forecast parity when a refit exists. |

Refitting writes predictions, comparison tables, figures and reports to `reports/modeling/`. Repeat runs replace that directory’s generated files. Published forecasts remain separate. Use a clean checkout for `--raw` because it rebuilds the panel. For the full workflow, see [reproduce.py](reproduce.py).

## Where to find things

| Stage | Code | Output or notes |
|---|---|---|
| Clean | [prepare_data.py](src/prepare_data.py) | [Cleaning rules](docs/data_cleaning.md) and [EDA notebook](notebooks/01_data_quality_and_eda.ipynb) |
| Build predictors | [build_features.py](src/build_features.py) | [Feature definitions](docs/feature_engineering.md) |
| Fit Poisson | [poisson.py](src/models/poisson.py) | [Method](docs/poisson.md) · [Results](reports/poisson) |
| Fit Ridge | [ridge.py](src/models/ridge.py) | [Method](docs/ridge.md) · [Results](reports/ridge) |
| Fit LightGBM | [Fixed training](src/models/lightgbm/fixed_train/evaluate_final_test.py) | [Method](docs/lightgbm.md) · [Results](reports/lightgbm) |
| Score | [compare_models.py](src/compare_models.py) | [Matched evaluation](reports/comparison) |
| Present | [plot_results.py](src/plot_results.py) and [build_report.py](src/build_report.py) | [Figure guide](docs/figures.md) · [Report](reports/report.md) |

The four-feature [alternative Poisson](src/models/poisson_alternative.py) and [rolling LightGBM](src/models/lightgbm/rolling_daily_refit) are supplementary experiments. The main workflow uses the models listed above.

![Matched model errors](reports/figures/05_model_comparison.png)

## Research questions and current findings

1. Do models improve on historical baselines? Compare three model families with lag-7 and seven-day-average forecasts on identical September device-day keys.
2. Does pooling devices help with 30/90 days of training history? The primary Poisson experiment finds lower September errors for local models at both lengths. Its shared specification retains a device-specific activity offset.
3. How do errors change on busy days? Use at least four recorded sessions, the training-period threshold. Report busy-day RMSE, signed bias and underprediction rate.

### Matched September results

All five methods are scored on the same 36483 device-days.

| Model | MAE | RMSE | Busy RMSE | Busy bias | Busy underprediction |
|---|---:|---:|---:|---:|---:|
| poisson_local90 | 0.8049 | 1.1779 | 2.6617 | -1.7008 | 81.8% |
| ridge | 0.7933 | 1.1582 | 2.5916 | -1.7341 | 84.3% |
| lightgbm_fixed | 0.7785 | 1.1304 | 2.5328 | -1.6164 | 82.7% |
| lag7 | 0.9382 | 1.5531 | 3.1956 | -1.5315 | 67.6% |
| mean7 | 0.8012 | 1.2028 | 2.6427 | -1.6439 | 80.8% |

Bias is prediction minus actual. Conditioning on high realized counts selects upward surprises. These busy-day results describe conditional errors. Compare forecast coverage separately in [coverage.csv](reports/comparison/coverage.csv).

## Experiment definitions

| Experiment | Model fit | Historical features |
|---|---|---|
| Primary Poisson | Daily refit on previous 30/90 calendar days | Recent device activity offset and weekday effect, smoothed using validation |
| Alternative Poisson | Daily refit on previous 30/90 calendar days | Four predictors; short local histories produce extreme validation forecasts |
| LightGBM primary LightGBM | One fit on February–August | Canonical 30-day feature lookback; L2 objective |
| Ridge | One fit on previous 90 days before each evaluation period | Weekday indicators, lags 1/7/14/28 and trailing means 7/28/90; alpha 10 |

Ridge and Poisson settings were selected using validation. The team had already inspected September during development. The final LightGBM configuration choice also considered September scores. Treat the table as a retrospective comparison. Different training schedules and feature sets make this a comparison of complete forecasting pipelines.

## Submission notes

The analysis covers historical evaluation in Scotland. Transfer to Vietnam requires local validation. Before submission, the team should verify the narrative, document actual contributions and individual reflections, and review course requirements for AI use. AI assistance included code, testing, visualization and report drafting.

## Team

Dang Tuan Minh · Nguyen Quy Tu · Nguyen Dinh Nam Khanh · Ngo Van Thang · Bui Anh Minh
