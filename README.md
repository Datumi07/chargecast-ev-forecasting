# ChargeCast — EV charging session forecasting

DATA2010 · VinUniversity

Forecast the number of recorded charging session starts per ChargePlace Scotland charging device for the next day.

> **V2 development:** frozen V2.1 data is tracked through Git LFS. Ridge, historical baselines and the shared benchmark runner are implemented. The original hash-verified loader is included; restore the original audited tests and other missing source files from the audit package before training. Real-data benchmark verification is pending. No V2 model scores have been verified. The historical V1 workflow, dashboard and published results remain on [main](https://github.com/Datumi07/chargecast-ev-forecasting/tree/main).

## Start here

- [Modeling handoff and experiment contract](docs/v2_modeling/README.md)
- [Frozen dataset manifest](data/processed/lifecycle_v2_1/FREEZE.json)
- [Ridge implementation](src/models/v21/ridge.py)
- [Historical baselines](src/models/v21/baselines.py)
- [P0 combined benchmark](src/models/v21/p0.py)
- [V2 benchmark runner](src/models/v21/benchmark.py)
- [V1 report and results](https://github.com/Datumi07/chargecast-ev-forecasting/tree/main/reports)

## Reproduce V2.1 (after restoring audit sources)

Use Python 3.12 and Git LFS from the repository root.

```bash
git lfs install
git lfs pull
python -m pip install -r requirements-full.txt
python -m unittest discover -s tests -p "test_v21_benchmark.py"
python -m unittest discover -s tests -p "test_v21_p0.py"
python -m unittest discover -s tests -p "test_v21_loader_integration.py"
# Restore original sources from the extracted audit before continuing:
python scripts/restore_v21_sources.py --source /path/to/extracted-audit --apply
python -m pytest tests/test_v21.py -q
python -m src.models.v21.p0
```

The P0 runner evaluates Ridge, Lag-7 and Mean-7 in one shared context and writes a matched comparison to `reports/benchmark_v21/comparison/daily_feed/baseline/p0_metrics.csv`. The naive baselines use raw as-of history; missing history falls back to the device training mean, then global training mean, with source and direct coverage recorded separately. The runner checks the frozen feature and manifest hashes and original loader hash before fitting. It uses both 30- and 90-day feature lookbacks, selects hyperparameters on July–August 2026, refits as of September 1, and scores the retrospective September test. The default scenario is daily_feed and the default target policy is baseline. Missing labels remain unknown; forecasts are expected counts, not rounded values. Run the original V2.1 audit tests as well after restoring the source.

## Repository guide

| Location | Purpose |
|---|---|
| `data/raw/` | Original input workbooks and CSVs (Git LFS) |
| `data/processed/lifecycle_v2_1/` | Frozen four-source dataset and feature manifests |
| `src/models/v21/` | V2.1 model implementations and shared benchmark runner |
| `tests/` | Synthetic and integration checks |
| `docs/v2_modeling/` | Experiment protocol and team handoff |
| `reports/benchmark_v21/` | Generated V2.1 predictions and metrics by model, scenario, target policy and window |
| `app.py`, other `src/` and `reports/` paths | Historical V1 pipeline and dashboard until migrated |

## Team workflow

| Workstream | Branch from integrated v2 | Deliverable |
|---|---|---|
| Ridge / integration | `feature/v21-p0-benchmark` | Ridge, baselines, runner and documentation |
| Group A | `feature/v21-poisson` | Shared Poisson model |
| Group B | `feature/v21-lightgbm` | Shared LightGBM model |
| Optional fourth model | separate branch after primary benchmark | Hurdle Ridge |

Open pull requests into `v2`, not `main`. Do not modify frozen inputs, change the experimental split, or publish V2 metrics before actual execution and review. Keep V1 artifacts separate. Update the dashboard only after the matched V2 results are verified.

## Team

Dang Tuan Minh · Nguyen Quy Tu · Nguyen Dinh Nam Khanh · Ngo Van Thang · Bui Anh Minh

AI assistance must be reviewed and disclosed according to DATA2010 policy. Model owners must be able to explain their code and independently verify their contribution.
