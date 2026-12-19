# ChargeCast Dataset V2: four-source reconstruction

This intermediate panel supplies reference targets for [feature reconstruction](lifecycle_v2_1.md).
Use the published frozen features for training and evaluation.

## Inputs and normalization

`config/input_manifest.json` defines 13 session and 13 independent device uptime
reports. `config/v2_auxiliary_manifest.json` defines 13 network performance
summaries and 13 ticket exports, September 2025–September 2026. The September 2025
network summary is named `CPS-CP-Report-September-2025.xlsx`; October's filename
contains `Performane`. All 52 originals are present. SHA256 fingerprints, source
rows, schemas and exclusions are audited. Network files contain 32 local-authority
rows, not a device registry. Formatting beyond actual table contents is ignored
and logged. Monthly uptime is on the source 0–100 percentage scale.

`com_id` is the normalized device key; site and connector identifiers are not
interchangeable with devices. V2 normalizes mixed string/numeric ticket IDs and
source aliases, parses CSV dates day-first and Excel datetime values as stored,
and preserves raw timestamp strings. Final statuses and root causes are export
snapshots. No row-level status history or actual publication timestamps exist.
Exact session duplicates use V1's documented field rule; valid starts with bad
energy/duration still count. Identical real sessions can be merged because there
is no reliable unique session ID. Core normalized records preserve raw values;
V1 retains the separate energy/duration cleaning implementation.

The raw ticket count is 16,127 read rows. This includes 319 completely empty rows
in the June export. These are audited as empty formatted rows, not duplicate
actual tickets. Nonempty ticket records total 15,808. Duplicate ticket IDs,
conflicting snapshots, timestamp order, closure missingness, distributions and
matching against both source populations are reported separately. Same-ID
conflicts within an export are quarantined. Across exports, features use the
latest snapshot actually available at a cutoff; future snapshots cannot rewrite
past predictors. Missing-ID/timestamp rows are never silently treated as events.

## Regeneration and validation

Run from the repository root after installing `requirements.txt` and fetching Git LFS data.

```bash
python -m src.lifecycle_data --raw data/raw --config config/lifecycle_v2_rules.json
python -m src.validate_lifecycle_artifacts
```

## Targets and device union

V2 retains every device seen in valid session records, uptime reports, or ticket
records with a parseable device ID and reported date. Ticket-only devices have
no session targets unless separate session evidence exists. Network aggregate
summaries supply no additional device IDs. All devices get the full 395-day
calendar, with before-first, within-span and after-last observation flags.
Session-only first observations use the recorded date; registry observations have
monthly precision. First observed never means installed, and last seen never
means removed. Lifecycle classification uses only published completed months,
with priority INACTIVE, NEW, ACTIVE, UNKNOWN. Thresholds are sensitivity heuristics,
not optimized operational labels. A month intersecting a known network gap cannot
establish absence. Publication and reliable reporting remain assumptions.

Raw daily counts and nullable validated targets are separate. V1's inherited
coverage policy is retained: dates in a device-report-month with session activity
are assumed observed, absent session days are inferred zeros, and entire empty
months stay unknown. Month edges, documented DST dates and August 1–2, 2026 remain
masked even for positive raw counts. Dates before first evidence stay missing.
Neither faults nor uptime overwrite targets, fill missing counts, establish
complete downtime, or independently verify zero demand. Additional undetected
within-month logging gaps remain a limitation of inherited zero inference.

## Availability and forecasting features

A monthly export is assumed available at its month end plus configurable delay
(default one day) and usable only on a strictly later date. September therefore
becomes usable October 2. This is a conservative simulation, not verified real
publication latency. Forecasting calendar row t uses only information strictly
before t. Current-month totals, later tickets, future closure dates and final
statuses never become contemporaneous predictors.

Timestamp/report-month mismatches are audited and retained in raw targets. Target
`label_available_date` is no earlier than the latest contributing export release.
Predictive session history freezes the initial matching-calendar-month snapshot
in `sessions_at_source_release`; late corrections from other workbook months are
excluded from predictor history. This explicitly separates retrospective target
counts from initial available inputs, so later observations cannot retroactively
change historical predictors. Consumers must also enforce label publication dates
when building historical training sets; `label_eligible` is an evaluation mask,
not permission to train on unpublished labels.

Session lags refer to exact calendar days. Rolling means and sample standard
deviations use released valid days only; empty statistics stay missing and the
default minimum count is two. Counts, missing indicators and fixed-window
coverage ratios retain how much history contributed. Missing days interrupt zero
streaks. The 30-day session feature allowlist contains 7/30-day rolling statistics;
the 90-day one also contains 90-day statistics. Both exports retain all panel rows.
No forward interpolation, fitted transformation or global feature imputation occurs.

Auxiliary predictors are fault and communication-ticket counts in past 7/30/90
calendar days, days since last reported fault, faults without a known closure,
recent published uptime and uptime age. The separate auxiliary table includes
all three windows; 90-day fault counts are excluded from the 30-day allowlist.
Known operating context (time since fault, closure evidence, latest uptime) is
not artificially truncated at the session lookback. Event counts use report dates
and require that the export containing the classification is already available.
A closure cannot take effect before both its timestamp and its source publication.
Status is never a feature. Counts before the first available ticket export remain
missing; zero after that means no matching reported event, not absence of faults.

Fault labels require the source root cause to contain 'fault'. Remote requests
are separate; stuck-cable and reboot support rows remain other_support because
the records do not establish the required fault scope. Root-cause changes are
only usable after their export release. `faults_without_known_closure` is a proxy,
not confirmed open faults or downtime: many Completed tickets lack closure dates.
A reliable count of known unresolved faults cannot be reconstructed without
status-change history and trustworthy closure logging. Connector faults can
coexist with sessions on another connector; communication failures can affect
reporting or control without proving zero demand.

## Evidence, reconciliation and profiling

Network reconciliation reports raw valid and deduplicated session counts against
authority totals, plus raw/nonempty ticket totals. Deduplication explains small
later count differences. Large early discrepancies are unresolved source-scope or
reporting differences; neither totals agreement nor uptime proves complete daily
capture. No aggregate count is redistributed into fabricated device-day targets.

Fault-day/coverage and device-month uptime/demand tables are retrospective EDA.
They investigate co-occurrence and cannot establish causation or classify each
missing day as a malfunction, low demand or missing transmission. Profiles contain
final-cutoff lifecycle, independent registry/session/ticket presence, utilization,
coverage and trend summaries. They are not historical features. Low/high use flags
use empirical quartiles; no group is removed. Sensitivity varies lifecycle
thresholds at the final fully available cutoff. PNGs 01–10 cover core EDA and
11–13 cover ticket types, network reconciliation and uptime/demand association.
