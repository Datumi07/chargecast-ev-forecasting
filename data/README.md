# ChargePlace Scotland data

[Monthly performance workbooks](https://chargeplacescotland.org/monthly-charge-point-performance/) cover September 2025 through September 2026. The [manifest](../config/input_manifest.json) selects 13 session and 13 uptime workbooks. See [ingestion audit](../reports/data_quality/ingestion_audit.csv) for row counts and SHA-256 checksums. Confirm redistribution terms with the provider before sharing workbooks.

Place the originals directly in raw/ and run `python reproduce.py --raw data/raw` from the repository root. Without originals, `python reproduce.py --refit` starts at the committed panel.

- **Daily panel** in processed/daily_panel.csv.gz has one row per string device ID (com_id) and reported_date. sessions_target counts recorded starts. Filter by target_valid and recommended_period. Missing counts stay unknown.
- **Monthly registry** in processed/registry_monthly.csv describes the monthly device population. Device identifiers are distinct from site identifiers.
- **Calendar** covers 395 days for 1,678 devices. Main training dates are February through June 2026, validation July and August, test September. Older rows supply history.
- **Limitations** include inferred zeros, retrospective cohort membership, potential logging gaps and uncertain time boundaries. Do not interpret the panel as live connector status.

See [cleaning decisions](../docs/data_cleaning.md), [daily fields](../docs/data_dictionary.csv) and [source fields](../docs/session_registry_dictionary.csv).
