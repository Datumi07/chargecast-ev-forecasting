# Forecast archives and current results

Use [released/](released/) for the publication-aware comparison. The [decision table](released/analysis/decision_table.csv) ranks configurations by published validation RMSE. [Research findings](released/analysis/research_findings.md) cover the three research questions.

The [Hurdle Ridge supplement](hurdle/daily_feed/baseline/summary.csv) adds a
two-stage count model. The rolling control under `released/rolling_legacy/`
uses the same publication cutoff as the primary comparison.

## Reproducing current results

Follow the [reproduction commands](../../README.md#reproduce-the-results) with a separate output directory. Keep row-level predictions, fitting logs and trial exports in `outputs/`. Publish reviewed aggregate tables and figures after verifying the run. Frozen data and manifests must remain byte-identical.
