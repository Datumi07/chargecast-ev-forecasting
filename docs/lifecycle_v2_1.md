# ChargeCast Dataset V2.1 freeze specification

V2.1 is a preprocessing and model-readiness release, not a forecasting benchmark.
V1 and V2 data/reports remain byte-for-byte baselines. Existing ingestion,
normalization, deduplication identity, dashboard and forecasting algorithms remain
unchanged. The old V2 feature builder is a legacy baseline with the independently
reported leakage; use only `model_data_v21.py` for the controlled V2.1 benchmark.

## Regeneration and audit commands

From the repository root, install the full requirements, then:

```powershell
python -m src.prepare_v21 --from-raw
python -m unittest tests.test_v21
python -m src.run_v21_tests
python src/check_features.py
python -m src.validate_v21
python -m src.report_v21
python -m src.freeze_v21
```

The delivered run executed raw normalization first and then
`python -m src.prepare_v21`; the latter verifies all 52 original hashes before
using those newly generated normalized files. `--from-raw` performs the same two
stages together. Both stages write only V2.1 folders. The existing V2 panel
provides the frozen retrospective target-quality baseline; regenerated counts
from the originals must agree device-day by device-day before proceeding.

Defaults: `config/lifecycle_v2_1.json`. Early-history sensitivity:

```powershell
python -m src.prepare_v21 --from-raw --config config/lifecycle_v2_1_no_early_history.json --output data/processed/lifecycle_v2_1_no_early
```

That writes separate data/report folders, retains originals and excludes session
history values before February 1, 2026. It does not erase prior device knowledge
or historical lifecycle context. The default includes early history when it falls
inside the explicit window; `early_history_influence.csv` quantifies the exposure.
Target evaluation remains February 2026 onward. Earlier network discrepancies
remain unresolved. A frozen output folder refuses regeneration; choose a new
`--output` for a distinct build rather than overwriting the freeze.

## Retrospective targets versus as-of historical input

The baseline `sessions_target`, `target_valid` and `is_inferred_zero` retain the
V2 target definition and raw counts. They are evaluation/training-label controls,
never the mask for a historical model predictor. `sessions_at_source_release`
is removed from V2.1 because the V2 implementation used a retrospective mask.

`asof_history.py` builds cutoff-by-history-day matrices from available session
records, published registry observations, published ticket evidence and coverage
knowledge. It computes as-of first observation, reporting evidence, valid history,
inferred zeros and counts independently of final targets and boundaries.
Publication uses `report_month` from each source workbook, not the month of a
potentially backdated event. With one-day delay, a May workbook is usable June 2.
An event cannot be known before its own day has finished.

The exact audit failure is tested without changing the June 3 cutoff. A May 15
session from the May source plus a backdated May 5 session from the unpublished
June source produce the same June 3 predictors as the original record alone:
lag_28 missing, valid_days_30 = 16, mean_sessions_30 = 0.0625.
Unpublished registry, tickets, coverage amendments and future device discovery
also have independent regression tests.

The unchanged V1 duplicate identity still determines distinct sessions. V2.1
recovers duplicate-copy provenance from the ingestion exclusion log and chooses
the earliest AVAILABLE copy per scenario. A later duplicate cannot remove an
already observed event merely because a different workbook occurs first in the
manifest. The final raw-count identity must still match the frozen V2 baseline.

Calendar boundaries/DST uncertainty stay masked for historical input. A known
network-gap amendment has an explicit knowledge date; future coverage knowledge
cannot revise earlier predictors. The default August gap becomes known August 3.
These are declared policies, not verified operational timestamps. Full as-of
historical masks are computed in code; sampled histories with masks and zero
indicators are exported for inspection.

## Scenario A: daily-feed simulation

Matching-calendar-month session events are assumed available at the next day's
cutoff. This is not evidence of a real daily feed. A positive matching-day event
starts a simulated monitored episode lasting the configured seven following days.
Within that episode an absent event may be inferred zero, except known coverage
masks. Registry presence and tickets never start monitored coverage. Days before
the first positive event or beyond the episode remain unknown until a completed
monthly source provides the separate monthly reporting evidence described below.
Positive partial days retain boundary/gap masking.

Cross-month corrections remain unavailable until their actual source workbook is
published. Completed published months can subsequently supply monthly coverage
in this scenario too. Current-month activity later in the month never validates
an earlier forecast before completion. Ticket root causes/closure snapshots and
uptime remain monthly even in this scenario. Final label availability also
remains monthly: simulated event receipt is not independent confirmation that a
final complete target was known the next day.

## Scenario B: monthly-report forecasting

Sessions, independent registry observations and ticket snapshots become usable
only after the source report month ends plus delay. In an already published
report month with session activity, as-of history permits inferred zero only
on/after the earliest evidence available at that cutoff and outside known masks.
Whole empty months remain unknown. Backdated corrections can change history only
after their source release. Sparse recent lags stay missing; no recent session
counts are synthesized. The daily and monthly scenarios have separate feature
exports, manifests, candidate masks and readiness summaries and must not be mixed
within a model benchmark.

## Known population, lifecycle and fixed context

All 4,147 baseline union IDs remain on the 395-day calendar. A row's
`device_known_asof` requires an available session, registry or ticket observation.
`forecast_candidate` uses that knowledge alone; future ground truth does not
control it. `history_sufficient` requires the designated full calendar window
plus at least two usable days by default. `forecast_eligible` combines the first
two masks. Known devices with inadequate history get `requires_fallback`; a future
benchmark must explicitly choose a fallback/method policy, not erase them.
`evaluation_eligible` additionally requires a valid retrospective recommended-period
target. Candidate coverage and evaluation coverage are reported separately.

Dynamic one-hot status has four fixed columns, not a final-cutoff category
retroactively assigned to history. Months present counts independent registry
months, months with sessions counts completed published session-report months,
months since first observation/presence ratio/recent presence/consecutive missing
months use published registry-or-session observations. Ticket-only knowledge does
not prove charging presence or make a device ACTIVE/NEW. Days since last available
session is scenario-aware. These fields are fixed device context; their historical
scope intentionally differs from the strict 30/90-day session-statistics windows.
EDA flags and final profile values never enter the allowlist.

Registry reliability is assessed separately from session reliability. Monthly
registry keys are unique/nonmissing and uptime scales valid. Their population
counts equal the network unit summaries except May/June/July's two extra devices
70071/70072 under `Perth & Kinross`, absent from summary authority spelling.
The delivered policy accepts these full device-report exports as registry-presence
evidence, including August; it does not assert an independently verified live
fleet census. `registry_reliability.csv` exposes the evidence and assumption.
Set `registry_reliable=false` or restrict reliable months to preserve UNKNOWN.

Presumed INACTIVE requires previous published registry presence and no registry
or session presence in the latest three completed reliable registry months. A
short session gap cannot invalidate the independent registry. Devices never in
a published registry remain UNKNOWN if session absence is ambiguous. Reappearance
can remove presumed-INACTIVE status. Ticket-only presence is not ACTIVE proof;
all labels remain observational proxies. No lifecycle status changes a target.

## Publication-aware model handoff

`model_data_v21.py` validates version, scenario, window, unique continuous keys,
per-row prediction cutoff, retrospective masks and allowlists. Frozen file hashes
are verified on load. Predictor lookback is separate from training duration,
model fitting origin and prediction date. A model fixed at July 1 can make later
daily predictions with later as-of predictors; this does not authorize a July 1
batch forecast using later information. Each export row is a one-day cutoff.

Training selection requires target nonmissing/valid, recommended period, causal
method eligibility, prediction date strictly before the fit origin and
`label_ready_at <= fit_origin`. The readiness date includes monthly coverage
publication, earliest boundary evidence available for that historical day and
all contributing counts. Unpublished calendar-past labels are excluded.
Conservative alternative targets are optional. No method reuses V1 feature builders.

`select_forecasts` uses candidate/method masks without looking at ground truth.
`evaluation_keys` then restricts to valid labels. `shared_evaluation_keys` explicitly
intersects keys across models/windows or target policies and rejects mixed scenarios
unless the caller explicitly requests a cross-scenario audit. It never implies
comparability of different label definitions without a shared-key analysis.

`NumericPreprocessor` fits median/mean values on loader-selected training only,
retains entirely missing columns with explicit zero constants (or configurable
error), and adds stable missing indicators without duplicating existing lag
indicators. All four status encodings stay fixed. Ridge/Poisson receive finite
values with stable dimensions. LightGBM retains numerical NaN. Complete-case
filtering is never required. `prepare_origin` performs handoff/preprocessing only;
it fits no forecasting estimator. Unknown/empty training configurations fail
explicitly rather than silently widening a training window.

At a monthly-publication origin, a trailing 30-day TRAINING duration can contain
no published labels even when the FEATURE window is 30 days. Use an explicitly
chosen training duration such as 90 days or all eligible published training, or
an explicit deferred/refit/fallback policy. This is an availability limitation,
not justification to include unpublished labels. Exact origin results are in
publication_selection.csv and preprocessing_smoke.json.

## Zero sensitivity and freeze limitations

The existing zero policy is retained unchanged as the baseline. A retrospective
conservative alternative withholds ONLY inferred zeros when they are after the
last observation, coincide with same-report-month communication faults, combine
other faults with reported uptime below 90%, or combine missing registry evidence
with at most two session rows that month. Low demand alone and all-13-month
registry presence do not remove baseline zeros. Positives and already missing
targets are unchanged. This is an uncertainty sensitivity, not recovered truth.

The alternative is an offline label-policy audit; scenario predictor histories
remain the explicitly declared as-of baseline policies. A future comparison
must share evaluation keys and state the training-label definition. It must not
claim accuracy gains simply because more uncertain targets were withheld.

The 4,291 baseline valid after-last-observation rows are investigated directly:
`after_last_observation_valid_rows.csv.gz` retains every row. The boundary denotes
last recorded evidence, not known removal; remaining days in an otherwise
active report month can be zeros under the inherited whole-month assumption.
They are unverified and are withheld by the conservative alternative. The audit
never retrospectively turns disappearance into zeros or removes low-use devices.
All-13-month low-use devices have a dedicated audit table.

Publication latency, timezone, unseen within-month gaps, root-cause adjudication,
status transition history and live daily coverage remain unverified. These are
accepted, documented assumptions for controlled retrospective experiments, not
claims of operational availability or improved forecast accuracy. No models or
dashboard were changed. Read the model-readiness checklist and remaining-issues
classification before benchmarking.

Optional input-coverage sensitivity: `config/lifecycle_v2_1_daily_positive_only.json`
sets the current-month monitoring carry to zero. Completed published monthly
coverage remains available. This configuration is supplied for a separately
registered experiment; it is not the delivered default and no accuracy comparison
has been run. `config/missing_features_v21.json` specifies the shared default
train-only preprocessing policy; callers can instantiate `MissingPolicy` from
that JSON or use the scenario manifest policy through `prepare_origin`.

For an independent rebuild without touching the accepted freeze, extract the audit
and the referenced raw archive into a repository checkout, install the recorded
environment, and choose a fresh output folder throughout:

```powershell
python -m src.prepare_v21 --from-raw --output data/processed/lifecycle_v2_1_rebuild
python -m src.run_v21_tests --output data/processed/lifecycle_v2_1_rebuild
python -m src.validate_v21 --output data/processed/lifecycle_v2_1_rebuild
python -m src.report_v21 --output data/processed/lifecycle_v2_1_rebuild
python -m src.freeze_v21 --output data/processed/lifecycle_v2_1_rebuild --archive chargecast_v2_1_rebuild_audit.zip
```

The full test harness records test IDs, skips, logs and environment versions.
`--extra-packages .audit_deps` was used only in this workspace; normal installations
do not need it. Saved legacy forecasts in the ZIP are fixtures for unchanged
existing tests and are not V2.1 forecasts. Profile observation dates/presence and
zero-sensitivity counts are EDA-only. Streaming gzip headers use fixed timestamps;
matching Python/library versions are needed for byte-identity across rebuilds.
