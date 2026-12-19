# ChargeCast V2.1 — Research findings and model decision

Derived from the published comparison tables, not a new fit or row-level audit. Selection uses only labels published by the September 1 fit origin. September is a retrospective test. Daily delivery and zero carry are simulated.

## RQ1 — Can learned models beat historical baselines?

Primary benchmark: daily feed, baseline labels, all published training. Each method's displayed window is chosen on validation RMSE, never September RMSE.

| Method | Feature days | Validation RMSE | Test RMSE | MAE | RMSE reduction vs same-window Mean-7 |
| --- | --- | --- | --- | --- | --- |
| LightGBM | 90 | 1.1462 | 1.1421 | 0.7819 | 8.14% |
| Categorical Ridge | 90 | 1.1639 | 1.1634 | 0.7998 | 6.42% |
| Shared Poisson | 90 | 1.1659 | 1.1640 | 0.8002 | 6.37% |
| Mean-7 | 90 | 1.2297 | 1.2432 | 0.8402 | 0.00% |
| Lag-7 | 90 | 1.5527 | 1.5626 | 0.9701 | -25.69% |

Validation recommends **LightGBM (90-day features)**. It scored RMSE 1.1421 on 39,512 matched September device-days. This is not a prospective performance guarantee.

## RQ2 — Does sharing help with limited history?

Compare local and shared weekday factors with the same fixed weekly offset and shrinkage grid. Training duration (calendar days of published labels) is independent of feature lookback.

| Feature days | Fit days | Local val | Shared val | Local test | Shared test | Local test reduction |
| --- | --- | --- | --- | --- | --- | --- |
| 30 | 30 | 1.2077 | 1.2225 | 1.2011 | 1.2189 | 1.46% |
| 30 | 90 | 1.1972 | 1.2222 | 1.1880 | 1.2188 | 2.52% |
| 30 | all | 1.1952 | 1.2223 | 1.1834 | 1.2187 | 2.90% |
| 90 | 30 | 1.2076 | 1.2231 | 1.2011 | 1.2202 | 1.57% |
| 90 | 90 | 1.1968 | 1.2230 | 1.1879 | 1.2197 | 2.60% |
| 90 | all | 1.1949 | 1.2230 | 1.1831 | 1.2195 | 2.99% |

The local offset has lower RMSE in 6/6 validation and 6/6 September comparisons. These offset controls isolate pooling more closely than comparing different learned representations. Shared regression versus device-specific offsets also changes features and functional form, so it does not establish a pooling-only advantage.

### Limited training duration

| Model | Feature days | 30 training days | 90 training days | All published |
| --- | --- | --- | --- | --- |
| Categorical Ridge | 30 | 1.1685 | 1.1727 | 1.1664 |
| Categorical Ridge | 90 | 1.1666 | 1.1691 | 1.1634 |
| Shared Poisson | 30 | 1.1758 | 1.2002 | 1.1702 |
| Shared Poisson | 90 | 1.1678 | 1.1923 | 1.1640 |
| LightGBM | 30 | 1.1603 | 1.1471 | 1.1455 |
| LightGBM | 90 | 1.1600 | 1.1446 | 1.1421 |

### Sparse available history

The strata use prior 30-day usable as-of session-history counts, not device age, and share common scored keys.

| Model | Valid days | Scored days | Devices | RMSE | Busy days | Busy RMSE |
| --- | --- | --- | --- | --- | --- | --- |
| LightGBM | 2-7 | 390 | 62 | 0.7248 | 7 | 3.3600 |
| Local offset | 2-7 | 390 | 62 | 0.8312 | 7 | 3.0677 |
| Shared offset | 2-7 | 390 | 62 | 0.8842 | 7 | 3.6581 |
| Shared Poisson | 2-7 | 390 | 62 | 0.8607 | 7 | 4.9904 |
| Categorical Ridge | 2-7 | 390 | 62 | 0.7711 | 7 | 3.7663 |
| LightGBM | 8-21 | 2806 | 231 | 0.5633 | 21 | 3.6412 |
| Local offset | 8-21 | 2806 | 231 | 0.7938 | 21 | 3.5041 |
| Shared offset | 8-21 | 2806 | 231 | 0.8358 | 21 | 3.6318 |
| Shared Poisson | 8-21 | 2806 | 231 | 0.5801 | 21 | 4.0009 |
| Categorical Ridge | 8-21 | 2806 | 231 | 0.6044 | 21 | 3.7756 |
| LightGBM | 22-30 | 36316 | 1392 | 1.1785 | 3557 | 2.5807 |
| Local offset | 22-30 | 36316 | 1392 | 1.2111 | 3557 | 2.6328 |
| Shared offset | 22-30 | 36316 | 1392 | 1.2473 | 3557 | 2.8704 |
| Shared Poisson | 22-30 | 36316 | 1392 | 1.2000 | 3557 | 2.6196 |
| Categorical Ridge | 22-30 | 36316 | 1392 | 1.1992 | 3557 | 2.6174 |

Sparse cases are uncommon, with very few busy labels. No-history devices are excluded; do not claim genuine cold-start reliability or full-network coverage.

## RQ3 — How do models behave on high-usage days?

Busy means actual recorded starts >= 4. Underprediction is prediction below truth, not a missed-alert rate. The number of busy days underestimated is derived from the published rate and count, not a new threshold-classification evaluation.

| Method | Feature days | Busy RMSE | Busy underprediction | Underestimated / busy | Overall bias |
| --- | --- | --- | --- | --- | --- |
| LightGBM | 90 | 2.5900 | 83.43% | 2,991/3,585 | -0.0099 |
| Categorical Ridge | 90 | 2.6284 | 84.88% | 3,043/3,585 | -0.0007 |
| Shared Poisson | 90 | 2.6365 | 83.46% | 2,992/3,585 | -0.0072 |
| Mean-7 | 90 | 2.6412 | 80.39% | 2,882/3,585 | 0.0389 |
| Lag-7 | 90 | 3.1396 | 68.93% | 2,471/3,585 | 0.0508 |

A low underprediction rate is not necessarily a good forecast: overprediction can reduce it. Inspect busy RMSE and bias together. Models estimate conditional mean demand, not upper capacity or a calibrated probability of being busy.

## Sensitivity and capacity to forecast

On each scenario's own validation population the following choices are locked; the common September intersection below is a separate diagnostic, not a tuning set.

| Scenario | Targets | Selected model | Feature days | Selection RMSE | Test RMSE (own keys) | Forecast coverage |
| --- | --- | --- | --- | --- | --- | --- |
| daily_feed | baseline | LightGBM | 90 | 1.1462 | 1.1421 | 49,399/124,410 (39.71%) |
| daily_feed | conservative | LightGBM | 90 | 1.1550 | 1.1481 | 49,399/124,410 (39.71%) |
| monthly_report | baseline | LightGBM | 90 | 1.2502 | 1.2994 | 49,041/124,410 (39.42%) |

Common September intersection: 36,085 device-days for all five experiments. These 90-day feature comparisons hold keys and labels constant.

| Model | Daily baseline | Daily conservative | Monthly baseline |
| --- | --- | --- | --- |
| Categorical Ridge | 1.1687 | 1.1669 | 1.2452 |
| Shared Poisson | 1.1714 | 1.1733 | 1.2545 |
| LightGBM | 1.1525 | 1.1522 | 1.2769 |

Differences reflect assumptions about delivery and retained labels, not observed live performance. The monthly ranking can change; do not choose settings after viewing September.

## Poisson feature diagnostics

| Removed group | Test RMSE | Change vs full |
| --- | --- | --- |
| aux | 1.1613 | -0.0026 |
| lags | 1.1726 | +0.0086 |
| lifecycle | 1.1671 | +0.0032 |
| month | 1.1640 | +0.0000 |
| none | 1.1640 | +0.0000 |
| rolling30 | 1.1650 | +0.0011 |
| rolling7 | 1.1683 | +0.0044 |
| rolling90 | 1.1714 | +0.0074 |
| weekday | 1.1634 | -0.0006 |

Keep the full validation-selected specification. Test ablation is descriptive; it does not justify selecting a smaller model using test outcomes.

## Release limits and next steps

- Row-level forecasts are local. This summary checks consistency of released aggregate tables only; run verify_release against the frozen features and forecast files for row-level evidence.
- Existing source-hash discrepancies, inferred-zero assumptions and missing receipt logs remain limitations.
- Hurdle and dashboard integration are separate work; do not imply that operational deployment is validated.
- AI-assisted research summary and consistency checks require team review and course-policy acknowledgement.
