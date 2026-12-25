# ChargeCast — EV charging session forecasting

DATA2010 · VinUniversity

Forecast the number of recorded charging session starts per ChargePlace Scotland charging device for the next day.

**Best daily-feed model** · LightGBM with 90-day features reduced RMSE by 8.14% against Mean-7 across 39,512 matched September device-days. This replay assumes daily data delivery. The [dashboard](#dashboard) opens with these published scores.

[Forecasting code](src/models/v21/) · [Published results](results/benchmark_v21/released/) · [Benchmark guide](results/benchmark_v21/README.md) · [Tests](tests/)

The [published results](results/benchmark_v21/released/README.md) use the [publication-aware protocol](docs/v2_modeling/alignment.md). The September 1 fit selected settings using 42,370 matched July labels. The 40,220 matched August labels became available September 2 and serve only as delayed diagnostics. September is a retrospective test.

## Final report

[Read the PDF](report/report.pdf) · [LaTeX source](report/main.tex) · [Build notes](report/README.md)

Install XeLaTeX (TeX Live or MiKTeX) and run this command from the repository root.

```sh
python report/build.py
```

This compiles the Overleaf source with the included figures. Use Times New Roman to match the submitted PDF.

## Exploratory data analysis

Open [ChargeCast_EDA.ipynb](notebooks/ChargeCast_EDA.ipynb) to explore missing counts,
device usage and the September test sample. The notebook includes three charts
and uses the CSV files in this repository. No model training is needed.

To rerun the notebook locally, use Python 3.12 from the repository root.

```bash
python -m pip install -r requirements.txt
python -m pip install "notebook>=7,<8"
python -m notebook notebooks/ChargeCast_EDA.ipynb
```

Select **Run All Cells** to regenerate the charts.

## Dashboard

[Modeling protocol](docs/v2_modeling/README.md) · [Full reproduction](#reproduce-the-results) · [Repository guide](#repository-guide)

Use Python 3.12 in a fresh virtual environment at the repository root.
One requirements file covers the dashboard, training and diagnostics.
For published results alone, run the following commands without training.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -p "test_app.py"
python -m streamlit run app.py
```

Overview compares overall and busy-day errors until predictions are available.
Model Comparison covers six methods at two lookbacks for July and September.
Error Analysis separates underprediction from missed alerts. Device Explorer
and Network Insights require local predictions for the chosen method and window.

For a full dashboard replay from the frozen features, stop Streamlit and run
the following commands in order. Stop on any nonzero exit code.

```bash
git lfs pull
python scripts/restore_v21_sources.py
python -m src.models.v21.alignment --output outputs/integration/released
python -m src.models.v21.hurdle --output outputs
python -m streamlit run app.py
```

Check the sidebar for 12 of 12 verified forecasts. If fewer appear, check
File issues and confirm both runs finished in this checkout. The loader checks
checksums, metadata, matched scores and agreement on shared observations.
Keep local prediction files out of Git. Hurdle remains supplemental.
The full study below also includes sensitivity analyses outside the dashboard.

## Research questions and model selection

- [Research findings](results/benchmark_v21/released/analysis/research_findings.md): matched RQ1–RQ3 results, local versus pooled controls, available-history strata, busy-day errors and sensitivity.
- [Decision table](results/benchmark_v21/released/analysis/decision_table.csv): validation-ranked settings, September diagnostics and coverage for each scenario/policy; selection never uses test RMSE.

Regenerate the aggregate-only summary with `python -m src.models.v21.research_summary`. Use `--release outputs/integration/released` for a separately reproduced release, and `--check` to detect stale summaries. This does not replace the row-level `verify_release` step.

## What the results support

- **Simulated daily feed.** With 90-day features and all published training, LightGBM achieved September RMSE 1.1421 on 39,512 matched device-days. Next-day delivery and seven days of monitoring after a positive event are assumptions. No live delivery logs verify them.
- **Monthly reports.** On the [36,085 device-days common to all runs](results/benchmark_v21/released/comparison/common_sensitivity.csv), 90-day LightGBM RMSE was 1.1525 with simulated daily delivery and 1.2769 with monthly publication. Categorical Ridge achieved 1.2452 under monthly publication. The release delay is assumed in both scenarios.
- **Limited history.** The [training comparison](results/benchmark_v21/released/comparison/training_history.csv) varies 30 days, 90 days or all published labels independently of 30/90-day feature lookbacks. Training can draw on other devices and older features. Only 390 matched September rows across 62 devices had 2 to 7 usable days in the preceding month. Devices without history were excluded. These results do not establish genuine cold-start performance.

The combined benchmark evaluates three LightGBM settings. The historical standalone runner uses four. Use a separate output directory for standalone experiments.

## Reproduce the results

Use Python 3.12 and Git LFS from the repository root.

```bash
git lfs install
git lfs pull
python -m pip install -r requirements.txt
python scripts/restore_v21_sources.py
python scripts/run_ci_tests.py
python -m src.models.v21.alignment --output outputs/integration/released
python -m src.models.v21.diagnostics --output outputs/integration/released
python -m src.models.v21.legacy_replay --output outputs/integration/released
python -m src.models.v21.ablation --output outputs/integration/released
```

### Sensitivity checks

Run both `alignment` and `diagnostics` once for each option below, keeping
`--output outputs/integration/released` on both commands.

| Option | Question |
|---|---|
| `--training-days 30` | How does a 30-day fitting period affect accuracy? |
| `--training-days 90` | How does a 90-day fitting period affect accuracy? |
| `--scenario monthly_report` | What changes when labels arrive monthly? |
| `--target-policy conservative` | How sensitive are results to the inferred-zero policy? |

After completing all four runs, compare common observations and verify the predictions.

```bash
python -m src.models.v21.sensitivity --output outputs/integration/released
python -m src.models.v21.verify_release --output outputs/integration/released
python -m src.models.v21.research_summary --check
```

The last command checks the published aggregate summary. The optional earlier
`alignment/` archive enables an additional comparison of label timing.
See the [audit](docs/v2_modeling/alignment.md) for source and line-ending
differences in the original experiment. These commands start from frozen features.

## Repository guide

| Location | Purpose |
|---|---|
| `data/raw/` | Original input workbooks and CSVs (Git LFS) |
| `data/processed/lifecycle_v2_1/` | Frozen four-source dataset and feature manifests |
| `src/models/v21/` | Model implementations and shared benchmark runner |
| `notebooks/` | Exploratory analysis with saved charts |
| `tests/` | Synthetic and integration checks |
| `docs/v2_modeling/` | Evaluation protocol and model selection |
| `report/` | Final PDF, LaTeX source and figure scripts |
| `results/benchmark_v21/` | Published results, research findings and Hurdle Ridge scores |
| `app.py`, `src/dashboard_v21.py`, `src/device_brief.py` | Streamlit dashboard and supporting modules |

The original snapshot records hashes for the complete development tree, including
retired files. The default source check requires the audited loader and its tests.
Use the historical checkout for investigating old sources. A strict full-tree
audit will report differences in this distribution.

The [data guide](data/README.md) explains why the reference panel and registry
are retained. The rolling Poisson control in `src/models/poisson.py` is used by
`legacy_replay.py` and checked by `verify_release.py`. The fixed-origin model
lives in `src/models/v21/poisson.py`.

## Hurdle Ridge experiment

Run after fetching the frozen LFS inputs. The synthetic tests need no dataset.

```bash
python -m unittest discover -s tests -p "test_v21_hurdle.py"
python -m src.models.v21.hurdle --output outputs
```

Logistic regression estimates the probability of any session. Ridge fits positive days
only. Multiply that probability by the conditional forecast floored at one session.
Keep fractional expectations. Each stage fits its own scaler on its training subset.
The gate uses fixed C=1. Both Hurdle and ordinary Ridge select alpha separately
per lookback on released validation labels, then refit at September 1.

See `outputs/hurdle_comparison/comparison/daily_feed/baseline/metrics.csv` for
matched 30/90-day scores and `delayed_metrics.csv` for late validation labels.
This exploratory run leaves the published model ranking unchanged.

[Hurdle results](results/benchmark_v21/hurdle/daily_feed/baseline/summary.csv)

| Feature days | Selected alpha | July RMSE | September RMSE | September MAE | Busy RMSE | Busy underprediction |
|---:|---:|---:|---:|---:|---:|---:|
| 30 | 10 | 1.163247 | 1.160339 | 0.800171 | 2.595554 | 83.35% |
| 90 | 0.1 | 1.160286 | 1.156476 | 0.793211 | 2.612539 | 84.16% |

On 39,512 September device-days, 90-day Hurdle reduced RMSE by 0.61% versus
ordinary 90-day Ridge. LightGBM 90d retains the lowest overall RMSE.
Hurdle 30d had lower error on the 3,585 busy device-days (at least four starts)
than Hurdle 90d.

These supplemental daily-feed baseline scores come from the team's console log.
July selection used 42,370 rows. Validation scores are rounded to six decimals.
Blank fields were absent from the log. Ridge scores and sample sizes agree with
the release at displayed precision. The exact training commit, input hashes and
cross-run row alignment have not been independently verified for this supplement.

## Team

Dang Tuan Minh · Nguyen Quy Tu · Nguyen Dinh Nam Khanh · Ngo Van Thang · Bui Anh Minh
