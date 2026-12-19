# ChargePlace Scotland data

## Forecasting benchmark

Use Git LFS to fetch the [frozen snapshot](processed/lifecycle_v2_1/FREEZE.json). The current pipeline combines session, registry, ticket and network data. See the [data dictionary](../docs/lifecycle_v2_1_dictionary.csv) and [reproduction instructions](../README.md#reproduce-the-results).

## Input data and reference tables

The [session and registry manifest](../config/input_manifest.json) and
[auxiliary manifest](../config/v2_auxiliary_manifest.json) describe 52 files
from [ChargePlace Scotland](https://chargeplacescotland.org/monthly-charge-point-performance/).
Check the provider’s terms before redistributing the workbooks.

- `processed/daily_panel.csv.gz` provides the reference cohort for coverage diagnostics.
- `processed/registry_monthly.csv` supports reconstruction and preservation checks.
- Use [the reconstruction procedure](../docs/lifecycle_v2_1.md) for raw-data audits.
  Training reads the frozen feature manifests. Keep the original snapshot intact.
