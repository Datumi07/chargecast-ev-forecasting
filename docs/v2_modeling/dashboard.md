# ChargeCast V2.1 dashboard handoff

Build on Streamlit in `app.py`. Keep the interface in English. A viewer should be
able to identify the best overall model, inspect one device-day and explain how
often the forecast misses busy days. This is a historical replay of next-day
session starts per Scottish charging device. It does not measure occupancy,
available connectors or queues.

## Inputs and ownership

- **Data integration** owns one cached loader and schema checks. Read
  [released scores](../../reports/benchmark_v21/released/comparison/daily_feed/baseline/metrics.csv)
  plus the [Hurdle supplement](../../reports/benchmark_v21/hurdle/daily_feed/baseline/summary.csv). Filter daily_feed and baseline.
  Use period, model and window as the unique key within this scope. Append only
  Hurdle from the supplement. Preserve missing metrics as unavailable.
  Label Hurdle as supplemental until the rerun is checked.
- **Overview and comparison** owns the default landing page and model charts.
- **Device and network** owns the historical replay, date filters and CSV export.
- **QA and methods** owns busy-day diagnostics, tests and documentation.
- **Integration lead** reviews the numbers, responsive layout and demo before merging.

## Required screens

1. **Overview.** Start with September 2026, LightGBM, 90-day features.
   Show RMSE, MAE, matched device-days and RMSE reduction against Mean-7
   at the same lookback. Explain the forecast unit and simulated daily feed
   above the fold. Link to model comparison and device replay.
2. **Model comparison.** Show Ridge, Poisson, LightGBM, Hurdle Ridge, Mean-7
   and Lag-7. Group 30d and 90d bars by model with a zero baseline, direct
   values and an accessible sortable table. Switch between July validation
   and September test. Indicate lower-is-better metrics. Keep the default
   model fixed by validation. Export the filtered table with source labels.
3. **Device and network replay.** Preserve device IDs as strings. Offer device
   search, date, model and lookback. Show predicted starts, retrospective
   actual and signed error (prediction minus actual). Plot daily actuals and
   forecasts with gaps for missing values. Network totals must report device
   coverage and use identical rows for each pair of totals. Rank forecast
   demand using predictions only. Export only the visible rows.
4. **Busy days and methods.** Define busy as actual starts >= 4. Display
   busy sample size, busy RMSE and the percentage of busy rows with prediction
   below actual. Explain that this retrospective group is unknown at forecast
   time. Show July selection, delayed August labels and September evaluation.
   Distinguish feature lookback from training duration.

## Row-level data and fallback

Run the [reproduction commands](../../README.md#reproduce-v21) with
`--output outputs/integration/released` and the [Hurdle command](../../README.md#hurdle-ridge-experiment).
Read `<root>/<model>/daily_feed/baseline/<window>d/test_predictions.csv.gz`.
Use `outputs/integration/released` for release models and
`outputs/hurdle_comparison` for Hurdle. Never train inside Streamlit.
Check run metadata and prediction hashes. Reject duplicate (com_id, reported_date)
keys, inconsistent targets or unequal matched key sets before comparative plots.
Use matched rows for scoring. Recompute filtered metrics from rows. Never average
daily RMSE or present the full-period score as a filtered result.

Without local predictions, keep the aggregate screens usable, disable unavailable
replay filters and explain how to generate the files. Never substitute V1 rows or
invent daily values from aggregates. Keep row exports out of Git.

## Acceptance checks

- A fresh checkout opens via `streamlit run app.py` with aggregate data alone.
  The six methods produce 12 rows per period across both lookbacks.
- September defaults show 39,512 rows, RMSE 1.1421, MAE 0.7819 and 8.14%
  improvement over Mean-7. July shows 42,370 rows. August never enters tuning.
- Hurdle 90d shows September RMSE 1.1565. Hurdle 30d shows busy RMSE 2.5956
  and 83.35% underprediction on 3,585 busy rows. Missing validation bias is N/A.
- Test missing archives, empty selections, zero busy rows, leading-zero IDs,
  mismatched keys and CSV export. Check that model changes refresh every chart.
- At 1366 x 768 and 390 px wide, labels stay legible, controls remain reachable
  and the page has no horizontal overflow. Use compact cards, labelled series,
  consistent decimals and no reliance on colour alone.
- Submit screenshots for both widths, test output and a one-minute walkthrough.
  Leave maps, live feeds and queue estimates outside this release.
