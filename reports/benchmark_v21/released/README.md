# ChargeCast V2.1 | Publication-aware experiment

**Use 90-day LightGBM with all eligible published training as the benchmark for the simulated daily feed.** Keep shared Poisson as an interpretable count model and categorical Ridge as a simple comparator. This is a research recommendation. Live receipt times and zero coverage have not been verified. September has already been inspected in previous development.

See the [methodology](../../../docs/v2_modeling/alignment.md) and [reproduction commands](../../../README.md). All results below supersede the archived alignment run for model selection.

## Research-question summary

See [research findings](analysis/research_findings.md) and the [validation-ranked decision table](analysis/decision_table.csv). These are reproducible interpretations of the released aggregates and explicitly distinguish model selection from September diagnostics. No model is refit and no new row-level metrics are claimed. Run `python -m src.models.v21.research_summary --check` from the repository root.

## Selection and timing

The July 1 fit produced July and August predictions. Only 42,370 common July labels published by September 1 contributed to tuning. The 40,220 August labels released September 2 were reserved for delayed diagnostics. No September labels were used to select parameters. Every fixed model refit on September 1 with the selected settings. Within September only allowed as-of predictors refresh. The separate rolling V1 control may refit on August labels starting September 2.

The table compares the same 39,512 September device-days per method before and after correcting selection. A change in validation population makes the old and new validation RMSE unsuitable for a direct improvement claim.

|Primary method|Feature days or rolling duration|Prior setting → corrected|Before RMSE|After RMSE|
|---|---:|---|---:|---:|
|Shared Poisson|30|alpha 0.01 → 0.1|1.170456|1.170239|
|Categorical Ridge|90|alpha 1000 → 100|1.163348|1.163415|
|Rolling local Poisson|90|strength 1 → 7|1.728271|1.728131|
|LightGBM|90|31 leaves, unchanged|1.142052|1.142052|

Other primary choices stayed fixed. Sensitivity runs also changed. On the monthly scenario's own 37,287 matched September days, 90-day LightGBM moved from 15 to 31 leaves, with the corresponding changes to minimum child size, learning rate and iterations. RMSE rose from 1.279122 to 1.299400. This is a cost of evaluating the feasible decision. Do not switch back based on September. [All timing comparisons](comparison/timing_change.csv).

## Primary comparisons

The 90-day models use all published eligible training rows since February. The rolling controls instead use 90 trailing calendar days. Validation and test populations are identical across methods within each period. Bias is signed prediction minus truth. Busy days have at least four recorded starts.

|Method|Selection RMSE|September RMSE|MAE|Bias|Busy RMSE|Busy underprediction|
|---|---:|---:|---:|---:|---:|---:|
|Lag-7|1.5527|1.5626|0.9701|+0.0508|3.1396|68.9%|
|Mean-7|1.2297|1.2432|0.8402|+0.0389|2.6412|80.4%|
|Rolling V1 local|1.7332|1.7281|1.1011|−0.2028|4.8574|96.8%|
|Rolling V1 shared|1.7641|1.7594|1.1267|−0.1788|4.9500|97.8%|
|Fixed local offset|1.1949|1.1831|0.8300|+0.0374|2.6397|82.3%|
|Fixed shared offset|1.2230|1.2195|0.8525|−0.0193|2.8772|89.2%|
|P0 Ridge|1.1650|1.1635|0.7996|−0.0035|2.6307|84.8%|
|Categorical Ridge|1.1639|1.1634|0.7998|−0.0007|2.6284|84.9%|
|Poisson without weekday|1.1673|1.1634|0.8004|−0.0139|2.6380|83.8%|
|Shared Poisson|1.1659|1.1640|0.8002|−0.0072|2.6365|83.5%|
|LightGBM|1.1462|1.1421|0.7819|−0.0099|2.5900|83.4%|

![Overall and busy-day forecast errors](comparison/daily_feed/baseline/errors.png)

LightGBM selected 31 leaves, 50 minimum child rows, learning rate 0.03 and 240 trees. It had the lowest selection RMSE. In September it reduced RMSE by 8.1% relative to Mean-7. Its mean absolute consecutive forecast change was 0.169 sessions, versus 0.185 for Poisson and 0.218 for categorical Ridge. Its 99th percentile absolute error was 4.08 sessions and its maximum was 14.06. The 30-day LightGBM variant did better on busy-day RMSE (2.5740). Neither model is a safe upper capacity estimate.

Of 124,410 candidate device-days, 44,800 and 49,399 received forecasts for the 30- and 90-day feature sets. Respectively 39,512 and 39,920 had usable labels. Common scoring retained 1,429 devices and 3,585 busy days. Lag-7 and Mean-7 relied on direct history for 86.4% and 95.7% of matched cases. The rolling local model at 90 days issued 49,008 direct forecasts among 49,399 eligible days, including 39,237 direct among 39,512 scored days. Remaining eligible predictions use published means.

[Primary metrics for both windows](comparison/daily_feed/baseline/metrics.csv) · [August diagnostics](comparison/daily_feed/baseline/delayed_metrics.csv) · [Rolling trials and coverage](rolling_legacy/trials.csv) · [Activity and history strata](comparison/daily_feed/baseline/segments.csv)

## Limited training history

Each row holds feature lookback fixed. Columns vary training duration only, with a separate validation search in each cell. Scores are matched September RMSE. The forecast origin remains unchanged.

|Model|Feature days|30 training days|90 training days|All published|
|---|---:|---:|---:|---:|
|Local offset|30|1.2011|1.1880|1.1834|
|Shared offset|30|1.2189|1.2188|1.2187|
|Shared Poisson|30|1.1758|1.2002|1.1702|
|Categorical Ridge|30|1.1685|1.1727|1.1664|
|LightGBM|30|1.1603|1.1471|1.1455|
|Local offset|90|1.2011|1.1879|1.1831|
|Shared offset|90|1.2202|1.2197|1.2195|
|Shared Poisson|90|1.1678|1.1923|1.1640|
|Categorical Ridge|90|1.1666|1.1691|1.1634|
|LightGBM|90|1.1600|1.1446|1.1421|

At July 1 the last eligible published date was May 30. The restricted ranges were May 1–30 and March 2–May 30. At September 1 they were July 1–30 and May 2–July 30. With 90-day features, September fits had 42,918, 133,087 and 282,246 eligible labels respectively. Missing and masked days count towards elapsed duration without supplying a label. No per-device backfill occurs.

Training on 30 published days was feasible. For 90-day LightGBM the gap between 90 training days and all history was small (1.1465 vs 1.1462 selection RMSE). Poisson performance was nonmonotonic. More history does not guarantee improvement. These fits borrow labels across devices and may use earlier feature context. Only 390 matched September days across 62 devices had 2–7 valid prior days within the last month. They included seven busy days. This is insufficient evidence for strong cold-start claims. No-history devices remain outside this comparison.

[Both periods and every training duration](comparison/training_history.csv) · [Independently verified populations](comparison/verified_populations.csv)

## Pooling and sensitivity

Under the same weekly offset, training duration, feature lookback and grid, the local weekday factors beat the shared ones in all six primary September comparisons. Both all-history controls selected strength 28. The learned log-link model changes the historical representation as well as sharing coefficients. Its advantage over the local offset cannot be attributed to pooling alone.

The [controlled ablations](comparison/ablation.csv) remove one predictor group at a time with the corrected full-model alpha held fixed. They are diagnostic. Effects can overlap. The 90-day model retained alpha 0.01. Lags and multi-scale history helped overall. Weekday effects had mixed results. Auxiliary ticket and uptime features did not consistently improve performance. The September Poisson mean squared Pearson residual was about 1.15. The model is useful for conditional means, without assuming calibrated Poisson intervals.

The [five-run intersection](comparison/common_sensitivity.csv) contains 36,085 common September device-days. For 90-day LightGBM, daily primary RMSE was 1.1525, conservative daily RMSE 1.1522 and monthly RMSE 1.2769. The monthly categorical Ridge score was 1.2452. Monthly LightGBM won monthly validation but lost to categorical Ridge in September. Treat the ranking as sensitive to data delivery. Conservative results apply only to retained labels and cannot establish the truth of withheld zeros.

All historical estimates depend on assumed receipt times and the remaining selection effects documented in the methodology. Evaluate prospectively with verified delivery logs before deployment. The archive, per-device predictions, settings and review scripts are local evidence. Team review and AI-use disclosure remain required.

## Integration provenance

The integrated rerun uses Group B's unchanged LightGBM estimator with
the corrected three-setting grid in alignment.py. The historical standalone
four-setting run is described [separately](../../../docs/v2_modeling/lightgbm.md).
The timing comparison uses archived forecasts only for its before column
and the associated prediction differences.

The git_commit field records the v2 base 7711a7848a9aa72f3ee4106b0132f212a7efbd81.
The rerun included the local changes in this integration. It used Python
3.12.10, NumPy 2.3.5, pandas 2.2.3, scikit-learn 1.8.0 and LightGBM 4.7.0.

|Experiment|Integrated run ID|
|---|---|
|Daily, 30 training days|`364c2bf1f4864c8ab0729cd6d5be8bb7`|
|Daily, 90 training days|`387046fca2874958a239d299ea8ff92d`|
|Daily, all published training|`4fbfd6a3e6d54c06a3ae00db48cadc95`|
|Daily, conservative labels|`0ba3705db8d148d7b3f59110b3a449c8`|
|Monthly reports|`ac3747f685bc4ce8a8d4c78f7c9ae994`|

- Fitting source SHA-256 from benchmark.source_hash() ? 0f73dc58f799007da62c5f1a8fdb4e8c46124bb3215a6babf6dab735f6135139
- Frozen manifest SHA-256 ? 30c392e8e45dbbda03757c5041aeee1f1ffd22ff85e0bd8566e4012e1f90a6ac
- Group B LightGBM Git blob ? d7ea1481196ff6a701f9886afa55ce968c4c1df2

The fitting digest uses working-tree bytes. For a checkout-independent
check, the SHA-256 below covers src/model_data_v21.py, src/models/poisson.py
and the twelve Python modules in src/models/v21. Sort the repository-relative
paths using forward slashes. For each file replace CRLF with LF, hash its
bytes with SHA-256, and append the path, one space, the lowercase hex digest
and LF to the input for the final hash.

    15e2827d5d9f12cf3593e47efdd8506b1bd680ddccabe3cae79a2fc1b433700a
