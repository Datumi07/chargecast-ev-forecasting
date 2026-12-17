# ChargeCast V2 — migration review (AI-assisted brainstorming draft)

Status: planning only. V1 remains the runnable baseline on main. This document is a discussion aid, not a completed implementation or a submission-ready report. Team members must review, adapt and independently validate their contributions in accordance with course requirements.

## Dataset and versioning
- Product name: ChargeCast V2; frozen technical dataset version: 2.1.
- Preserve V1, its saved predictions and metrics. Tag the accepted V1 commit before promotion.
- Use data/processed/lifecycle_v2_1/ as the canonical frozen location. Preserve FREEZE.json, manifests, hashes and exact contents. Do not rename internal files or regenerate in place.
- Original sources: ChargePlace Scotland monthly performance workbooks, September 2025–September 2026, 52 files across sessions, uptime, fault tickets and network summaries.
- Frozen panel: 4,147 devices, 1,638,065 device-days, 756,393 baseline valid targets; 350,954 inferred zeros. These are dataset audit figures, not forecasting results.
- Store large artifacts separately or via Git LFS after verifying redistribution permissions and reviewing source fields for private information. Do not publish the raw workbooks or derived row-level data pending that review.
- Source: https://chargeplacescotland.org/monthly-charge-point-performance/

## Proposed benchmark protocol
- Next-day expected recorded sessions per device. Primary daily_feed simulation; monthly_report sensitivity. The daily feed is not verified live availability.
- Use baseline target and conservative sensitivity, 30/90 calendar-day feature lookbacks, shared predictor manifests and publication-aware loader.
- Fixed fitting origins July 1 and September 1, 2026. All eligible published training labels in the recommended period before each origin. Validation July–August; retrospective test September. Never tune on test.
- Fit imputation and scaling only on selected training rows; compare on identical eligible device-date keys; report coverage, missing truth and fallback separately.
- Primary RMSE; secondary MAE, bias, busy-day RMSE (Y >= 4). Preserve nonnegative continuous expected counts.
- Ridge, Poisson, LightGBM and optional two-stage hurdle (Logistic Regression + conditional Ridge). Historical mean and lag-7 baselines. Compare four model approaches only; do not broaden scope.
- Hurdle: classify Y > 0 on valid training labels; fit positive-count conditional mean on Y > 0 only; expected prediction = probability times positive conditional mean. Do not threshold the probability for expected count forecasts.
- Proposed ablation: demand/calendar, coverage, lifecycle, uptime, tickets. Shared evaluation keys and unchanged tuning protocol.

## Team implementation/review checklist
- [ ] Verify source redistribution permissions and inspect fields.
- [ ] Independently review V2.1 preprocessing and course AI-use requirements.
- [ ] Import frozen assets and reviewed source without overwriting V1; verify hashes.
- [ ] Model owners integrate through shared model_data_v21 loader and test 30/90 windows.
- [ ] Save parameters, fit origin, scenario, target policy, coverage, prediction keys and metrics.
- [ ] Compare V1/V2 on matched keys and report expanded coverage separately.
- [ ] Update root/data/model/report documentation and dashboard only when corresponding implementation and benchmark results are verified.
- [ ] Review as a team, retain V1 tag, then promote V2.

No V2 benchmark results have been produced by this planning change. No raw data, model implementation or frozen data assets are included in this commit.
