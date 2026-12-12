## ChargeCast | Forecasting daily session starts

DATA2010   /   VinUniversity   /   ChargePlace Scotland

Dang Tuan Minh, Nguyen Quy Tu, Nguyen Dinh Nam Khanh, Ngo Van Thang and Bui Anh Minh

An operator preparing for tomorrow needs to know which devices may see more use. We estimate the number of sessions starting on a given device on the next calendar day. A site may have several devices. Two days with equal counts can have very different queues.

We ask whether forecasting models improve on recent history, whether devices benefit from sharing weekday effects, and how large the errors are on busy days.

![ChargeCast | Forecasting daily session starts](figures/01_input_sizes.png)

The monthly files span September 2025 through September 2026. Workbook row counts below include unvalidated rows. The large early files illustrate why counting spreadsheet rows would misrepresent charging activity.

Across 36,483 matched September device-days, fixed LightGBM reduced RMSE by 6.0% relative to a seven-day mean. Busy days remained difficult.

## Which days can we score?

We retained 1,063,079 session records after removing 29 duplicate copies using a composite rule. Flags on energy or duration do not automatically invalidate a session start.

The monthly registry intersection contains 1,756 devices. Only 1,678 had matching sessions. This favors established devices and excludes openings and closures that a live service would encounter.

Of 662,810 device-days, 550,274 could be scored. These include 247,818 inferred zeros. A day without a session is treated as zero only under the within-month logging assumption and outside masked periods.

![Which days can we score?](figures/03_label_coverage.png)

Entire silent months, uncertain date boundaries and a network gap remain unknown. The chart shows why dropping or zero-filling every blank day would change the population.

Monthly coverage is known retrospectively. Even an eligible zero could reflect an outage. Live use would require an independent uptime signal and verified timestamp conventions.

## From historical counts to forecasts

February to June 2026 defines the initial training period. July and August support validation. We replay September one day at a time. For day D, lagged counts and rolling summaries end on D minus one. Earlier September observations can enter later September forecasts.

Zero is the most frequent training count. Weekday averages vary, and large counts are rare. These patterns motivate a same-weekday baseline and a smoother mean of valid observations from the previous seven calendar days.

Ridge combines weekday indicators, lags and trailing means with a penalty on coefficient size. Median imputation, missing indicators and scaling are fitted on training data. Validation selected a 90-day fit and penalty 10. Negative predictions are clipped to zero.

![From historical counts to forecasts](figures/04_training_patterns.png)

Shared LightGBM fits successive trees to reduce squared error. Its 30 days refer to feature history. The final fit uses February through August and includes a categorical device ID. The fixed models update inputs daily while keeping their fitted weights.

Local Poisson instead updates its weekday effects every day. This difference in training schedule matters when interpreting the comparison.

## RQ1  |  Do the models beat recent history?

We join on device and date and check agreement on the observed count. All five forecasts exist on 36,483 of 39,564 eligible rows. Missing lag-7 forecasts restrict this comparison.

MAE averages absolute misses in sessions. RMSE weights large misses more heavily. Both are pooled across device-days, so devices with more valid days contribute more.

LightGBM recorded MAE 0.7785 and RMSE 1.1304. The seven-day mean recorded 0.8012 and 1.2028. This represents a 2.8% reduction in MAE and a 6.0% reduction in RMSE.

![RQ1  |  Do the models beat recent history?](figures/05_model_comparison.png)

Ridge reached RMSE 1.1582. Local Poisson improved RMSE over the seven-day mean but its MAE was slightly higher. A model can reduce the size of large misses without improving the average absolute error.

These runs compare complete pipelines. Their predictors and fit schedules differ. September results informed the final LightGBM choice, so its lead is retrospective and needs a fresh test.

## RQ2  |  Should devices share weekday effects?

A quiet device has few observations for any one weekday. Pooling can stabilize its estimate but can hide systematic differences between devices.

The Poisson model multiplies a smoothed recent activity level by a weekday factor. Both variants keep a local activity level. The shared variant estimates one set of weekday factors across devices. The local variant estimates a set for each device.

We refit using only the previous 30 or 90 calendar days. Validation selected smoothing strength 28 by averaging MAE across the four configurations.

With 30 days of history, local RMSE was 1.1904 and shared RMSE was 1.1967 on 39,513 paired rows.

![RQ2  |  Should devices share weekday effects?](figures/06_shared_local.png)

With 90 days of history, local RMSE was 1.1784 and shared RMSE was 1.1947 on 39,550 paired rows.

Local effects produced a small improvement in both comparisons. Sharing supplied forecasts even when local fitting lacked valid targets. Coverage and error therefore favor different choices. The two windows have different paired samples, limiting direct comparisons.

## RQ3  |  What happens on busy days?

The training 90th percentile defines a busy day as at least four starts. There were 3,281 such rows in the matched sample. Bias is forecast minus actual.

LightGBM had busy-day RMSE 2.5328 compared with 2.6427 for the seven-day mean. Its mean signed error was -1.62 sessions and it forecast below the observed count on 82.7% of these days.

Lag-7 undershot less often (67.6%) yet its busy-day RMSE was 3.196. Frequency alone misses the severity of an error.

![RQ3  |  What happens on busy days?](figures/07_busy_day_errors.png)

Selecting days by their realized counts favors upward surprises. These conditional errors cannot establish overall bias or identify tomorrow's busiest devices in advance.

If shortages are especially costly, a future evaluation could define the relative costs of under- and overprediction before fitting and test an upper quantile forecast.

## What the pilot can support

On the 523 matched days with at least eight starts, the average observed count reached 9.97. LightGBM predicted 7.12 on average. Grouping by actual outcomes highlights missed peaks. Calibration would instead group by forecast value.

The Streamlit pilot lets a user select a device and date, compare five forecasts and inspect the recorded or inferred outcome. Missing dates remain blank. A fractional forecast is an expected count. It does not guarantee an available connector.

For planning in this cohort, fixed LightGBM gave the smallest matched errors. Keep the seven-day mean as an inexpensive benchmark. The gain is modest and the test covers one month.

![What the pilot can support](figures/08_actual_groups.png)

A prospective evaluation should freeze the pipeline, enroll devices using information available at the forecast origin, and repeat the comparison over multiple seasons. Application in Vietnam would require local logs, coverage checks and new validation.

Source: ChargePlace Scotland, Monthly Charge Point Performance, September 2025 to September 2026. Workbook names and checksums are in config/input_manifest.json and reports/data_quality/ingestion_audit.csv.
