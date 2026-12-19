# ChargeCast — EV charging session forecasting

DATA2010 · VinUniversity

Forecast the number of recorded charging session starts per ChargePlace Scotland charging device for the next day.

**Best daily-feed model** · LightGBM with 90-day features reduced RMSE by 8.14% against Mean-7 across 39,512 matched September device-days. This replay assumes daily data delivery. The [V2.1 dashboard](#dashboard) opens with these published scores.

[Forecasting code](src/models/v21/) · [Published results](reports/benchmark_v21/released/) · [Data and forecast archives](reports/benchmark_v21/README.md) · [Tests](tests/)

The [corrected V2.1 results](reports/benchmark_v21/released/README.md) use the [publication-aware protocol](docs/v2_modeling/alignment.md). The September 1 fit selected settings using 42,370 matched July labels. The 40,220 matched August labels became available September 2 and serve only as delayed diagnostics. September is a retrospective test.

## Research-question evidence and model decision

- [Research findings](reports/benchmark_v21/released/analysis/research_findings.md): matched RQ1–RQ3 results, local versus pooled controls, available-history strata, busy-day errors and sensitivity.
- [Decision table](reports/benchmark_v21/released/analysis/decision_table.csv): validation-ranked settings, September diagnostics and coverage for each scenario/policy; selection never uses test RMSE.

Regenerate the aggregate-only summary with `python -m src.models.v21.research_summary`. Use `--release outputs/integration/released` for a separately reproduced release, and `--check` to detect stale summaries. This does not replace the row-level `verify_release` step.

## What the results support

- **Simulated daily feed.** With 90-day features and all published training, LightGBM achieved September RMSE 1.1421 on 39,512 matched device-days. Next-day delivery and seven days of monitoring after a positive event are assumptions. No live delivery logs verify them.
- **Monthly reports.** On the [36,085 device-days common to all runs](reports/benchmark_v21/released/comparison/common_sensitivity.csv), 90-day LightGBM RMSE was 1.1525 with simulated daily delivery and 1.2769 with monthly publication. Categorical Ridge achieved 1.2452 under monthly publication. The release delay is assumed in both scenarios.
- **Limited history.** The [training comparison](reports/benchmark_v21/released/comparison/training_history.csv) varies 30 days, 90 days or all published labels independently of 30/90-day feature lookbacks. Training can draw on other devices and older features. Only 390 matched September rows across 62 devices had 2 to 7 usable days in the preceding month. Devices without history were excluded. These results do not establish genuine cold-start performance.


Run the combined benchmark for primary outputs. Its three LightGBM settings are defined in alignment.py. The separate Group B entry point retains its original four settings. Give individual estimator entry points a separate `--output` folder to avoid replacing part of a combined run.

## Start here

- [Modeling handoff and experiment contract](docs/v2_modeling/README.md)
- [Frozen dataset manifest](data/processed/lifecycle_v2_1/FREEZE.json)
- [Ridge implementation](src/models/v21/ridge.py)
- [Historical baselines](src/models/v21/baselines.py)
- [Combined baseline benchmark](src/models/v21/p0.py)
- [V2 benchmark runner](src/models/v21/benchmark.py)
- [Historical V1 report](reports/report.md)

## Dashboard

From the repository root, use Python 3.12 in a fresh virtual environment.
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
python -m pip install -r requirements-full.txt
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

## Reproduce V2.1

Use Python 3.12 and Git LFS from the repository root.

```bash
git lfs install
git lfs pull
python -m pip install -r requirements-full.txt
python -m unittest discover -s tests -p "test_v21_benchmark.py"
python -m unittest discover -s tests -p "test_v21_p0.py"
python -m unittest discover -s tests -p "test_v21_loader_integration.py"
python -m pytest tests/test_v21.py tests/test_v21_alignment.py tests/test_v21_release.py -q
python scripts/run_ci_tests.py
python -m src.models.v21.alignment --output outputs/integration/released
python -m src.models.v21.diagnostics --output outputs/integration/released
python -m src.models.v21.legacy_replay --output outputs/integration/released
python -m src.models.v21.ablation --output outputs/integration/released
```

Keep `--output outputs/integration/released` throughout. Repeat alignment and diagnostics with the same flag on both commands for each sensitivity (`--training-days 30`, `--training-days 90`, `--scenario monthly_report`, `--target-policy conservative`). Then run `python -m src.models.v21.sensitivity --output outputs/integration/released` for a common-key comparison across runs and `python -m src.models.v21.verify_release --output outputs/integration/released` to verify saved predictions against frozen features. When the earlier sibling `alignment/` archive is available, verification also produces the September timing comparison. The rolling replay uses primary results only. Forecasting starts at the cleaned snapshot. The original audit package is only needed for missing or changed required sources. The audit documents two source mismatches and one policy file with different line endings. The freeze remains unchanged.

The separate baseline runner (`python -m src.models.v21.p0 --output outputs/baselines`) evaluates Ridge, Lag-7 and Mean-7 in one shared context and writes a matched comparison to `outputs/baselines/p0/comparison/daily_feed/baseline/p0_metrics.csv`. The naive baselines use raw as-of history; missing history falls back to the device training mean, then global training mean, with source and direct coverage recorded separately. The runner checks the frozen feature and manifest hashes and original loader hash before fitting. It uses both 30- and 90-day feature lookbacks, selects hyperparameters only on validation labels released by September 1 (July in this snapshot), refits as of September 1, and scores the retrospective September test. The default scenario is daily_feed and the default target policy is baseline. Missing labels remain unknown; forecasts are expected counts, not rounded values.

## Repository guide

| Location | Purpose |
|---|---|
| `data/raw/` | Original input workbooks and CSVs (Git LFS) |
| `data/processed/lifecycle_v2_1/` | Frozen four-source dataset and feature manifests |
| `src/models/v21/` | V2.1 model implementations and shared benchmark runner |
| `tests/` | Synthetic and integration checks |
| `docs/v2_modeling/` | Experiment protocol and team handoff |
| `reports/benchmark_v21/` | Published aggregate results and an index of earlier experiments |
| `app.py`, other `src/` and `reports/` paths | V2.1 Streamlit app and supporting modules alongside historical V1 artifacts |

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

[Hurdle results](reports/benchmark_v21/hurdle/daily_feed/baseline/summary.csv) · [Dashboard implementation brief](docs/v2_modeling/dashboard.md)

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

## Team workflow

| Workstream | Branch from integrated v2 | Deliverable |
|---|---|---|
| Ridge / integration | `feature/v21-p0-benchmark` | Ridge, baselines, runner and documentation |
| Group A | `feature/v21-poisson` | Shared Poisson model |
| Group B | `feature/v21-lightgbm` | Shared LightGBM model |
| Optional fourth model | integrated in `v2` | Hurdle Ridge experiment |

Target `v2` for integration pull requests. Do not modify frozen inputs, change the experimental split, or publish V2 metrics before actual execution and review. Keep V1 artifacts separate. Update the dashboard only after the matched V2 results are verified.

## Team

Dang Tuan Minh · Nguyen Quy Tu · Nguyen Dinh Nam Khanh · Ngo Van Thang · Bui Anh Minh

AI assistance must be reviewed and disclosed according to DATA2010 policy. Model owners must be able to explain their code and independently verify their contribution.
