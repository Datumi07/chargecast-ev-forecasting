# Forecasting audit and experiment decisions

## Findings before fitting

The starting main snapshot 6cd516d lacks the audited loader. The original experiment base
1a7210f already includes it (976a1d7), the original test (e2b6f48), corrected
manifest line endings and measured P0 artifacts despite the README's pending
status. The integration rerun uses the later v2 base 7711a78. The
snapshot arrived in a60f9f8. The earlier notebook, documentation and dashboard describe a different population.
They remain available in the [historical checkout](https://github.com/Datumi07/chargecast-ev-forecasting/tree/233d84ec4b5b6e235c46a6cb6ebef98af669f530).

Both panels span September 2025 through September 2026 (395 days). V1
conditioned on all 13 registry months and a matching session. That excludes
entrants, departures and silent devices using future information. V2.1 keeps
the union across sessions, registry, tickets and network inputs, then requires
as-of discovery and history. Of 4,147 IDs only 3,898 have any usable target.
The universe still comes from retrospective files. Registry presence does
not establish uptime. Sparse and intermittently reporting devices are less
likely to be scored, and the common intersection compounds this selection.

|Panel|Usable / total|Unknown|Inferred zero / usable|Mean|Variance|Max|
|---|---:|---:|---:|---:|---:|---:|
|V1|550274 / 662810|112536|247818 (45.0%)|1.336|3.832|35|
|V2.1|756393 / 1638065|881672|350954 (46.4%)|1.308|3.822|54|

Device IDs come from sessions, registry and usable tickets. Network summaries
are aggregate checks. Summing the monthly flags in presence_monthly_v21.csv
shows session IDs dropping 3,617 to 2,404 between October and November 2025
while registry IDs fell just 2,782 to 2,738. Aggregate network starts fell
107,909 to 102,839. Investigate reporting scope and ID continuity before
attributing the change to utilization. Even with the union cohort, labeled
devices fell from 3,625 in September 2025 to 1,433 in September 2026.
The September 2026 panel has 40,124 valid labels and 84,286 unknowns.
Conservative policy removes 31,091 zeros overall and 1,537 that September.

Whole empty months remain unknown. Inside active months silence can reflect
logging loss or dates outside actual operation. Gap and clock masks help
but do not establish true zeros. Conservative labels withhold suspect zeros
(after last evidence, communication faults, low reliability plus faults,
or absent registry with at most two sessions). This can bias counts upward.
Daily feed simulates event delivery with seven-day carry. Monthly publication
can make recent lags unavailable. Neither substitutes retrospective validity
for knowledge at prediction time.

Marginal Poisson predicts 27.0% zeros. Mixing Poisson means estimated per
device weighted by valid days gives 43.5% (V1 42.9%). This descriptive
in-sample calculation uses the whole panel, never as X. Heterogeneity explains
much of the gap. Evaluate conditional means and residuals before assuming a
separate zero process. Avoid distributional intervals under equidispersion.

V1 Ridge shifts on a rectangular calendar and Poisson counts usable days
inside calendar slices. Dropping unknown rows first would compress time.
Their historical final labels and V1 LightGBM split filters lack V2 release
controls. Daily refitting on yesterday's final label would leak. The old
LightGBM 31-leaf configuration and iteration counts used another cohort.
V2 P0 already handles training label publication, train-only imputation and matched keys.
Its numeric weekday treats Sunday as far from Monday. Test categorical
weekday encoding and stronger Ridge shrinkage against that control.

## Locked design

Follow the [handoff](README.md). Predict July and August from the July 1 fit.
Use matched RMSE on labels with label_ready_at <= September 1 only for
selection. The primary validation population has 42,370 usable July keys.
The other 40,220 are August labels released September 2. They enter only
retrospective diagnostics after selection. The combined all_eligible summary
is retrospective too. Use matched and delayed_metrics.csv for separate
scores. The same release rule applies to the original rolling replay.
Never use August diagnostics or September scores to change the selected
configuration. Recommend by validation RMSE with bias, tail performance, coverage
and stability checks. September has already informed V1 development.
Use the frozen loader at both origins, with all published eligible training
from February and 30/90 calendar days of session features. For the separate duration
experiment compute the latest date A among eligible published targets at
each origin. Include dates from A minus (N minus 1) days through A for
N = 30 or 90. Pass the full distance from the origin to this lower bound
to the audited loader and assert exact training indices. Fit preprocessing
on this subset. The calendar includes missing days. No per-device backfill
or target imputation occurs. The last eligible dates are May 30 and July 30.
Longer feature history may precede the training slice. Lifecycle context
may predate the session window. This measures limited labeled training
history, not device age. A literal trailing 30 days at either origin still
has no released eligible labels.
Compare local and pooled weekday factors, then remove the fixed unit
elasticity of the weekly offset by learning log-count history effects.
Use the same shared keys throughout. Never pool scores across scenarios.

## Implemented comparisons

* Lag-7 and Mean-7 consume exact calendar features. The frozen mean requires
  two valid days. Unavailable values use the published device training mean,
  then the global training mean. These are prediction fallbacks only.
* The rolling replay calls V1's original forecast_origin function with the
  previous 30 or 90 calendar rows. Remove unpublished or ineligible labels
  before each daily fit. Retain the original prior strengths 1, 7 and 28.
  If the original implementation abstains, use the same fallback hierarchy
  fixed at the period origin. This diagnostic has a different refit schedule
  and exports every history-eligible forecast with direct, matched and
  delayed flags. At each rolling cutoff, only then-released labels enter
  the daily fit. For example, August labels can enter September 2 refits,
  while the strength selected on September 1 stays locked. Monthly publication usually leaves its
  most recent week empty, returning the offset to one.
* The fixed offset controls use the same smoothed weekly level (sum + 1)
  / (valid + 1) but with daily as-of history. For a lone day the manifest
  suppresses its mean. Recover a known zero or a lag-1/lag-7 value, otherwise
  use the neutral prior level one. Fit weekday ratios (sum of counts + s)
  / (sum of levels + s) separately per device or across all devices. An unseen
  device-weekday gets ratio one. The local estimates shrink towards a neutral
  effect. No retrospective device profile or known exposure to uptime exists.
* Shared Poisson uses a log link, train-only median and indicator handling,
  log1p of lag counts, history means, standard deviations, recencies and
  fault counts, standardized predictors and L2 regularization. Weekday
  indicators represent the weekly cycle. Compare against dropping weekday.
  Newton-Cholesky fits use alpha 0.01, 0.1, 1 or 10. Convergence warnings stop
  the combined run. The response stays on the count scale. The exponential
  link returns a positive expected count. It can extrapolate sharply.
* P0 Ridge is unchanged. The weekday variant one-hot encodes day of week
  and adds alpha 1000 to 0.1, 1, 10 and 100. Check the overlapping grid
  before attributing gains to weekday alone. LightGBM uses native NaNs and
  indicators, deterministic CPU regression with seed 42 and three fixed
  (leaves, minimum child rows, learning rate, trees) choices (7,200,.05,120),
  (15,100,.05,160), (31,50,.03,240). Negative estimates clip to zero.
* Every fixed model trains once per origin and window. Predictions are
  continuous. Every forecast day uses that day's allowed features. This
  assumes an as-of update before each forecast, not a month-ahead forecast.
  Never refit the imputer, scaler or model on the evaluation period.

## Reading the outputs

See [results](../../reports/benchmark_v21/released/README.md). Each model
folder stores matched flags, predictions including unscored history-eligible
rows, selected settings, trials, feature allowlist, training dates and coverage.
The integration rerun started from v2 at 7711a78 with the proposed
changes applied locally. The git_commit field records the base revision.
The [run record](../../reports/benchmark_v21/released/README.md#integration-provenance)
identifies the fitting snapshot, package versions and run IDs. The
corrected three-setting grid lives in alignment.py. The upstream Group B
factory and four-setting standalone grid remain unchanged. The historical
Group B reports use an earlier selection rule and remain separate.
Regenerate all stages in one checkout before verifying new forecasts.
Source digests include local line endings. Do not mix files from separate
runs. Model-specific transformations above apply to the allowlist.

The source check found 68 of 70 matching hashes. The runner and archived
UI test differences (`src/run_v21_tests.py`, `tests/test_app.py`) predate this
work. The archived UI test is recoverable from c4e05de with CRLF.
The runner source remains unresolved. The loader and original audit test
match. effective_policy.json differs only in newlines, with 18 of 19
artifacts matching exactly. No frozen file was rewritten or resealed.
Raw regeneration is unverified. The conservative after-last-observation
rule uses retrospective evidence. The previous truncation check found no
affected retained training zeros but cannot certify all historical revisions.

The combined runner records a run ID, estimator settings and iterations,
package versions, a hash of the fitting sources, the freeze digest and
prediction digests. Recheck using the same working tree. Comparisons fail
on mixed runs, changed fitting source, digest mismatches or inconsistent
selection. The versioned forecast files retain the older archive separately.
No actual message receipt times verify daily delivery or the assumed monthly
delay. The seven-day monitoring carry is simulated. Confirm late corrections,
outages and receipt times before using the results operationally.

Segments use identical device-days grouped by the current 30-day as-of mean
and valid-day count even for 90-day forecasts. These measure available history,
not device age. Stability is mean absolute forecast change on adjacent matched
calendar days within device and segment. Report p99 and maximum absolute
errors, busy RMSE and fraction predicted below truth for actual counts >=4.
Conditioning on high realizations tends to produce underprediction even for
a calibrated conditional mean. Bias is predicted minus actual.

Paired RMSE intervals use 2,000 circular seven-calendar-day block resamples
with seed 42, retaining devices together on each date. Differences are versus
the 90-day shared offset. These percentile ranges describe date sensitivity
conditional on fitted models and observed devices. They omit model-selection
and retraining uncertainty. September contains only about four weekly blocks.
No significance or future generalization claim follows.

AI-assisted local implementation and analysis require DATA2010 owner review.
