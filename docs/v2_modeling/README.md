# ChargeCast V2 — Modeling handoff (Poisson & LightGBM)

> AI-assisted brainstorming and review notes, not a submission-ready implementation. Each model owner must understand, independently implement and verify their work within the DATA2010 course policy. Do not report results until measured.

## 1. Objective and scope

Predict the expected number of **recorded charging session starts per device per next day**. It is not a prediction of unique customers, connector uptime, charging duration, or future energy use. V1 stays on main; develop on v2-based branches. Core methods: Ridge, Poisson, LightGBM and Hurdle Ridge. Do not add more algorithms.

V1 kept a stable cohort (1,678 devices). V2.1 retains 4,147 union devices on 395 days (1,638,065 device-days); 756,393 valid baseline targets, including 350,954 inferred zeros, and 881,672 unknown targets. Union inclusion does not mean every device-day is fit/evaluation eligible. Four sources: sessions, uptime registry, tickets and network summary. Lifecycle is rule-based observational evidence, not actual live status; no retrospective profiles or same-day label fields as predictors.

## 2. Get the exact frozen inputs

After the lead integrates the reviewed source and data, fetch v2, create a personal branch (e.g. v2/poisson or v2/lightgbm), install the full requirements and Git LFS if the team distributes artifacts that way. If not distributed via Git, obtain the same authorized archives from the lead. Use Python 3.12 as in the existing repo. Do not rerun V1 feature engineering or regenerate the frozen folder.

Data root: `data/processed/lifecycle_v2_1/`. Require `FREEZE.json` status READY_FOR_CONTROLLED_BENCHMARK and verify hashes. Per scenario (daily_feed or monthly_report), load features_30d.csv.gz or features_90d.csv.gz and corresponding predictors_30d.json / predictors_90d.json. Keep com_id as string, dates parsed, target missing as missing. Review docs/lifecycle_v2_1.md, src/model_data_v21.py, tests/test_v21.py and the implementation/readiness reports once integrated. Do not mix scenarios or use the legacy lifecycle_v2 export.

## 3. Shared experimental contract

| Setting | Locked value |
|---|---|
| Primary scenario | daily_feed (simulated matching-day event feed; seven-day inferred-zero carry) |
| Secondary scenario | monthly_report (published monthly sources only) |
| Feature lookbacks | 30 and 90 calendar days |
| Training duration | all eligible published history, training_days=None |
| Validation fit origin | 2026-07-01 |
| Validation dates | 2026-07-01 through 2026-08-31 inclusive |
| Final fit origin | 2026-09-01 |
| Retrospective test dates | 2026-09-01 through 2026-09-30 inclusive |
| Target policy | baseline first, conservative sensitivity later |
| Tuning | validation RMSE only; no test-informed selection |
| Metrics | RMSE, MAE, bias (predicted minus actual), RMSE on actual >=4, coverage |
| Fit strategy | fixed at each origin; daily as-of features for subsequent days |

July 1 fit cannot see June labels published July 2. September 1 fit cannot see August labels published September 2. Lookback is feature history, not training duration. Do not substitute a 30-day fit or silently widen it. Earlier months may contribute permissible feature history, not pre-February targets. Test is retrospective because V1 already inspected September.

## 4. Loader contract (read the source)

- load_features(folder, scenario, window) -> (frame, manifest). Use manifest['predictors'] only. It checks feature/manifest hashes when FREEZE.json exists.
- prepare_origin(f, manifest, fit_origin, prediction_dates, training_days=None, model='poisson' or 'lightgbm', target_policy='baseline') -> training, candidates, preprocessor, X_train, X_predict, evaluation_keys.
- Training y = training['y_selected']; fit only on eligible rows. The returned candidates are selected independently of future targets. X_train and X_predict match their row order.
- shared_evaluation_keys([(f30,m30),(f90,m90)], dates, target_policy='baseline') computes common keys (com_id, reported_date). Use one common validation/test set across windows and methods. Merge one-to-one; never rely on row position after sorting. Do not silently drop missing predictions.
- NumericPreprocessor is fitted on selected train only. Poisson: finite median-imputed data with missing indicators. LightGBM: native NaN and indicators. Never refit preprocessing on evaluation. Do not fill missing Y or use target_valid, label_ready_at, retrospective device_status, future coverage, or complete_features as X.
- Candidates needing fallback are reported separately; do not assign zero on assumed inactivity or select by future truth. Report total forecast_candidate, forecast_eligible, actual predictions and scored keys. Do not call V1 loaders.

## 5. Group A — Poisson

Recommended primary specification: shared/global Poisson regression with log link, same allowed features and training protocol as Ridge/LightGBM. Explain why nonnegative count targets motivate Poisson and why exp(linear score) produces positive conditional expected counts. A penalized PoissonRegressor is a suitable candidate if permitted by course scope. Fit a scaler on X_train only if used; apply identical transform to X_predict. Start with a small validation-only alpha grid (e.g. 0.01, 0.1, 1, 10); record convergence, iterations and failures. Do not log-transform Y then exponentiate without accounting for bias. Do not add an offset unless its definition and availability are justified; legacy local/shared-offset V1 is a separate historical comparison, not identical to the new shared specification. Check observed zeros, dispersion and residuals; excess zeros alone do not prove zero inflation. Save 30d/90d results separately. Explain why predictions need not be integer counts.

## 6. Group B — LightGBM

Recommended primary specification: shared LGBMRegressor with regression/L2 objective (aligned with RMSE and prior V1). Use exactly the manifest predictors, native NaN plus loader indicators; no scaling required. Keep tuning small and reproducible: e.g. choose a few combinations of num_leaves, learning_rate, min_child_samples and n_estimators; record random seed and settings. If early stopping is used, reserve validation only and use the selected iteration count for the final refit. Do not pass September test data to early stopping. Fix random seed (suggest 42), record library version and runtime. Clip negative predictions to zero before scoring, never round. Explain feature importance as descriptive, not causal. Do not add rolling refit, alternative objective or extra model before primary 30/90-day benchmark.

## 7. Outputs and fair comparison

Proposed output directory: reports/benchmark_v21/{poisson,lightgbm}/<scenario>/<window>d/ (separate per target policy if necessary). Save validation/test predictions keyed by com_id, reported_date; columns y_true (nullable), y_pred, model, scenario, window, fit_origin, target_policy. Store candidate/forecast coverage including unscored rows; keep matched evaluation scores separate from all-eligible scores. Also save hyperparameters, training row count, predictor list, preprocessing policy, elapsed time, errors/limitations, commit and dataset provenance. Use same naive lag-7 / historical-mean baseline definition agreed by team lead; report fallback/missing coverage explicitly. No fabricated predictions or metric files.

Expected primary test counts from supplied audit (not model scores): daily_feed 30d eligible labels 39,512, 90d 39,920; monthly_report 30d 37,287, 90d 39,659. Candidate rows 124,410 per scenario/window. Exact shared keys must be computed, not hard-coded. Check matched y_true equality across methods. Metric definitions: MAE = mean abs(error), RMSE = sqrt(mean squared error), bias = mean(error), busy RMSE on y_true >=4; coverage report numerators and denominators.

## 8. PR acceptance checklist

- [ ] Branch based on v2; no edits to V1 or frozen data/hash manifest.
- [ ] Owner can explain method, feature availability and target policy.
- [ ] Shared loader used; all training dates/label_ready_at respect origin.
- [ ] No evaluation-fit imputation/scaler/tuning; no test-tuned hyperparameters.
- [ ] Both lookbacks evaluated on same validation/test keys; no duplicate keys.
- [ ] Predictions finite and nonnegative; no rounding or fabricated targets.
- [ ] Coverage/fallback and missing targets documented.
- [ ] Tests for synthetic edge cases and actual artifact integration; test results logged.
- [ ] Reproduction command and measured metrics supplied; no claimed accuracy gain without evidence.
- [ ] Owner reviews and records actual contribution/AI usage under course requirements.

Order: integrate and verify snapshot -> primary daily_feed benchmark -> compare -> monthly_report and conservative sensitivity -> feature ablation -> dashboard. Each owner opens a PR into v2; do not merge directly to main.
