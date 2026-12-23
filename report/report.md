# ChargeCast

## Page 1

```text
Final Project Report
College of Engineering and Computer Science
DATA2010 Data Science Programming
December 2026
Instructor:
Dr. Mo El-Haj
Project Title:
ChargeCast: Publication-Aware Next-Day
EV Charging Session Forecasting
GitHub Repository:
github.com/Datumi07/chargecast-ev-forecasting
Team Members:
Dang Tuan Minh (Leader) ID: V202502188
Nguyen Quy Tu
ID: V202502163
Bui Anh Minh
ID: V202502451
Nguyen Dinh Nam Khanh ID: V202502768
Ngo Van Thang
ID: V202502237
```

## Page 2

```text
1
Introduction, Dataset, and Experimental Design
1.1
Problem Statement and Research Questions
Even neighbouring public EV chargers can see very different levels of use. One may record
several sessions a day while another sits idle for long stretches. These patterns can help network
operators decide which chargers to monitor most closely and when to schedule maintenance
during quieter periods. Studies of station-level forecasts and of how charging behaviour varies
over time and across locations support analysing individual chargers [
1
,
2
].
Incomplete records make these patterns harder to interpret. A charger may have no recorded
sessions on a given day because usage was low, the device was offline, or the report was incom-
plete. Treating all three situations in the same way can lead to misleading forecasts. Reporting
delays also create what forecasters call the ragged edge. A session can take place before its
record becomes available for forecasting [
3
].
We built ChargeCast to estimate how many charging sessions will start at each device the next
day. Let
denote the number of recorded starts at device
on calendar day
. Our forecast
estimates
where
contains only information available at the forecast cutoff. The target is a recorded start
count, not unmet demand, queue length, occupancy or delivered energy.
We ask three questions:
•
RQ1 (Accuracy):
Do trained models reduce next-day RMSE and MAE relative to Lag-7
and Mean-7?
•
RQ2 (Pooling and Limited History):
Does pooling weekday patterns across devices out-
perform device-specific factors when observable recent history is sparse?
•
RQ3 (Busy Days and Robustness):
How far and how often do forecasts fall short on busy
days (
starts), and do rankings hold under publication delays and stricter zero-inference
rules?
1.2
Dataset Provenance, Cleaning, and Exploratory Analysis
ChargePlace Scotland (CPS) publishes monthly operational workbooks covering public charge
points across Scotland [
4
]. We archived 52 files covering 13 months (September 2025 to Septem-
ber 2026; 395 calendar days) and tracked them with SHA-256 manifests [
5
,
6
]. We used four
types of source data to build the panel. Table
1
lists their main variables. Raw workbooks remain
governed by provider terms and are stored via Git LFS without asserting a separate redistribution
licence.
Source
Main variables
Use
Session exports
Device ID, start timestamp, energy,
duration
Target (daily starts), lags, rolling
statistics
Registry and uptime
reports
Monthly registry presence, uptime Lifecycle and uptime features
Service tickets
Fault and communication reports Lagged fault features
Network summaries Network-level totals
Aggregate checks only
Calendar (derived) Weekday, month
Calendar features
Table 1.
Raw data sources and derived calendar features used in ChargeCast.
1
```

## Page 3

```text
We stored device IDs as strings and dropped records with missing IDs or unreadable timestamps.
We retained 1,063,079 valid starts after using a composite key to remove 29 duplicates. No
unique session ID exists across workbooks, so two real sessions with identical metadata may
have been merged. We flagged records with extreme energy or duration readings and kept them
because their start times were valid.
1.2.1
Exploratory Data Analysis
At first, we kept only devices that appeared in every monthly file. That rule let future records
determine which devices qualified for earlier forecasts. We corrected this by using the union of
known device IDs and evaluating eligibility at each forecast cutoff. The panel grew from 1,678
to 4,147 devices. Months without session evidence remain unknown; inferred zeros exclude
masked month boundaries, daylight-saving transitions and the 1–2 August 2026 network gap.
Figure 1.
Exploratory analysis: (a) monthly label status, including the October–November 2025 reporting
shift; (b) distribution of mean daily starts among devices with at least 30 usable days, generated from the
EDA notebook’s device profiles [
7
,
8
]. Both panels use full-period data for exploration, not training.
Missingness and reporting coverage.
Unknown days account for 53.8% of the 1,638,065
device-days (Figure
1
a). Treating these as zeros would reduce the mean from 1.31 to 0.60 starts
per device-day. The number of session-export IDs fell from 3,617 to 2,404 between October
and November 2025, signalling that reporting changes can distort usage trends. We start model
training in February 2026 to avoid the earlier reporting anomalies.
Device heterogeneity.
Among the 3,670 devices with at least 30 usable days, 61% recorded
fewer than one session per day on average. In contrast, 160 devices averaged at least four
daily sessions. A network-wide average can therefore obscure how much usage varies from one
charger to another (Figure
1
b). Among usable labels, 46.4% are inferred zeros; a Poisson model
at the network mean predicts 27.0% zeros, while a mixture of device-specific means predicts
43.5%. This observation led us to compare local and shared estimates in RQ2.
2
```

## Page 4

```text
1.3
Publication-Aware Protocol, Features, and Metrics
ChargeCast tracks event and publication dates separately in
asof_history.py
, so backdated
entries cannot leak into earlier predictors [
6
]. For example, under monthly delivery, a May ses-
sion first appearing in the June workbook is available only from 2 July. It cannot enter a forecast
made in June. We tested two delivery schedules, a
simulated daily feed
(next-day session arrival
with 7-day zero monitoring; monthly tickets and uptime) and a
monthly report
(workbooks avail-
able on day 2 of the next month). Table
2
lists the chronological milestones. We selected models
using July labels (42,370 keys). August labels (40,220 keys) arrived too late. We treat September
scores as retrospective because we had already examined that month during development.
Milestone (2026) Eligible labels and experimental role
1 July fit
Published February to May labels (through 30 May); predictors refreshed daily
from July to August.
1 September selection 42,370 matched July labels were used to select hyperparameters and lookback
by RMSE.
1 September refit Published February to July labels (through 30 July); fixed models forecast
September (39,512 keys, 1,429 devices).
2 September check 40,220 matched August labels arrived after selection; diagnostics only.
Table 2.
Chronological fit, selection, and evaluation milestones under the simulated daily feed [
8
].
The feature manifests specify 44 predictors (30-day lookback) and 53 predictors (90-day look-
back): weekday and month indicators, lags (1, 7, 14, 28 days) with missing flags, rolling statistics
and coverage (7, 30, 90 days), lifecycle indicators, days since last session, and lagged ticket and
uptime features. We keep every calendar date in the index so that a 7-day lag always refers to
the same weekday in the previous week. Eligibility requires a known device and at least two
usable history days. For errors
on matched device-days, we compute
RMSE
MAE
Bias
(1)
RMSE gives larger errors greater weight, MAE measures the typical absolute miss in starts, and
bias shows systematic over- or underprediction. We use validation RMSE to choose configu-
rations before inspecting test scores [
9
]. The pipeline builds features as of each cutoff, aligns
scored keys across models, and verifies published summaries against the released benchmark
files [
10
].
Replicating the full evaluation.
After installing project dependencies (Section 4), restore the
frozen inputs and generate local replay forecasts:
git lfs pull
python scripts/restore_v21_sources.py
python -m src.models.v21.alignment --output outputs/integration/released
python -m src.models.v21.hurdle --output outputs
3
```

## Page 5

```text
2
Data Science Questions
2.1
RQ1: Can Trained Models Beat Simple Historical Baselines?
2.1.1
Introduction
Weekly routines favour historical baselines, but gaps and faults weaken them. Can trained mod-
els improve next-day accuracy?
2.1.2
Approach
Using the same splits and keys in
src/models/v21/
[
10
], we test two baselines and three
model families with 30- and 90-day feature sets:
•
Baselines (Lag-7, Mean-7):
Lag-7 repeats last week’s same-day count. Mean-7 averages
valid days last week (at least two), falling back to device then global training means. Direct
history covered 86.4% and 95.7% of September rows, respectively.
•
Categorical Ridge:
L2-penalised linear regression [
11
] with seven one-hot weekday dum-
mies, train-only median imputation, and standardisation.
•
Shared Poisson (Group A, our Poisson sub-team):
Penalised log-link model log
[
12
] solved via Newton–Cholesky with log
count and recency transforms
and one-hot weekdays.
•
Shared LightGBM (Group B, our boosting sub-team):
Gradient-boosted trees [
13
] with
L2 loss, seed 42, native missing values, and missing indicators (negative predictions clipped
to zero; fractional expectations kept).
2.1.3
Analysis
Tables
3
and
4
report the search grids and matched-key performance.
Model
Search grid (selected on July RMSE
)
90d winner
Categorical Ridge
; train-only median and scale
Shared Poisson (A)
; log
, Newton–Cholesky
LightGBM (B) (leaves, min_child, lr, trees): (7, 200, 0.05, 120), (15, 100,
0.05, 160), (31, 50, 0.03, 240); seed 42
(31, 50, 0.03, 240)
Weekday offsets Shrinkage strength
(local vs. shared)
Validation-picked
Table 3.
Hyperparameter search grids and July-validation-selected settings (90-day daily feed) [
10
].
Model (90-day) July val. RMSE
Sep test RMSE
Sep test MAE
Bias Gain vs. Mean-7
LightGBM
{lightgbm.validation}
{lightgbm.rmse}
{lightgbm.mae}
+8.14%
Categorical Ridge
{ridge_weekday.validation}
{ridge_weekday.rmse}
{ridge_weekday.mae}
+6.42%
Shared Poisson
{poisson.validation}
{poisson.rmse}
{poisson.mae}
+6.37%
Mean-7
{mean7.validation}
{mean7.rmse}
{mean7.mae}
0.00%
Lag-7
{lag7.validation}
{lag7.rmse}
{lag7.mae}
%
Table 4.
RQ1 benchmark under the simulated daily feed (90-day features; errors in sessions per device-
day) [
8
].
LightGBM cut September RMSE by 8.14% versus Mean-7 and 1.84% versus Categorical Ridge.
Ridge and Shared Poisson nearly tied. Lag-7 was 25.69% worse than Mean-7. A 90-day look-
back slightly improved all trained models and raised coverage from 36.01% (44,800) to 39.71%
(49,399 of 124,410).
4
```

## Page 6

```text
Figure 2.
RQ1 results: (a) July validation vs. September test RMSE; (b) 30-day vs. 90-day lookback
RMSE, with candidate coverage (44,800 vs. 49,399 of 124,410 candidates) [
8
].
2.1.4
Discussion
In RQ1, all trained models beat both baselines. LightGBM’s ability to model nonlinear relation-
ships may partly explain its advantage over Ridge and Poisson, although the improvement was
relatively small. In a replay respecting publication dates, the original rolling Poisson methods
trailed the fixed offsets, suggesting the revised design suited this benchmark better. Our Hurdle
Ridge prototype predicts whether any sessions occur and then how many. Its RMSE of 1.1565
was 0.61% below Ridge with numeric weekday coding (1.1635). We omit it from Table
4
be-
cause the verified release lacks row-level results. Extending the lookback from 30 to 90 days
reduced LightGBM’s RMSE by only 0.0034 but enabled 4,599 additional forecasts. In this ex-
periment, the main benefit of a longer history was improved coverage. These findings come
from one retrospective test month and assume daily delivery, so the ranking may not hold in
other seasons.
2.2
RQ2: Does Sharing Weekday Patterns Help with Limited History?
2.2.1
Introduction
Pooling may stabilise weekday estimates for chargers with little history, but one profile can
misrepresent commuter and leisure peaks on different days.
2.2.2
Approach
In
src/models/v21/poisson.py
[
10
], both controls share a smoothed weekly baseline
, where
is the total of valid starts in the previous seven days and
is the number of valid days (
when empty). The shrunk factor
, with
, is
(2)
The shared offset groups
by weekday network-wide; the local offset groups by device–
weekday pair (
if unseen). We test all six combinations of lookback (30, 90 days) and fit
duration (30 days, 90 days, all published labels ending 30 July: 42,918, 133,087, and 282,246
labels), plus bins of usable history in the prior 30 days (2 to 7, 8 to 21, and 22 to 30 days; 0 to 1
days excluded). Paired dots show the local–shared gap in each configuration, and grouped bars
starting at zero compare the history bins.
5
```

## Page 7

```text
2.2.3
Analysis
Figure
3
and Table
5
compare local and shared offsets across fit durations (Panel A) and sparse-
history bins (Panel B). Device-specific offsets beat pooled offsets in all six validation and six
September comparisons. With a 90-day lookback and all published training labels, local offsets
reduced RMSE by 2.99% (1.1831 vs. 1.2195; paired difference
, 95% circular 7-day
block-bootstrap
, 2,000 resamples). With 30-day fits, local gains remained
1.46% (30d) and 1.57% (90d).
Figure 3.
RQ2 results: (a) local vs. shared weekday offsets across all six configurations; (b) September
RMSE by usable history in the prior 30 days [
8
].
Panel A: Training duration (all 39,512 matched September rows; 90-day features)
Fit duration (labels) LightGBM Cat. Ridge Shared Poisson Local offset Shared offset
30 days (42,918)
1.1600
1.1666
1.1678
1.2011
1.2202
90 days (133,087)
1.1446
1.1691
1.1923
1.1879
1.2197
All published (282,246)
1.1421
1.1634
1.1640
1.1831
1.2195
Panel B: Usable history in the prior 30 days (all published labels; 90-day features)
Usable days (rows; busy) Dev. LightGBM Cat. Ridge Shared Poisson Local offset Shared offset
2 to 7 (390; 7)
62
0.7248
0.7711
0.8607 0.8312
0.8842
8 to 21 (2,806; 21)
231
0.5633
0.6044
0.5801 0.7938
0.8358
22 to 30 (36,316; 3,557) 1,392
1.1785
1.1992
1.2000 1.2111
1.2473
Table 5.
RQ2 September test RMSE
. Bold marks the best model per row; an asterisk marks the better
controlled offset [
8
].
In Panel B, local offsets had lower RMSE in every bin: 2 to 7 days (0.8312 vs. 0.8842), 8 to
21 days (0.7938 vs. 0.8358), and 22 to 30 days (1.2111 vs. 1.2473). LightGBM had the lowest
RMSE in every bin (0.7248, 0.5633, 1.1785). With 90 days of training data, it came within
0.0025 RMSE of the full fit (1.1446 vs. 1.1421).
2.2.4
Discussion
In the controlled comparison for RQ2, device-specific weekday adjustments consistently out-
performed pooling across the network, even for chargers with little recent history. The lower
RMSE in the sparse bins (0.56 to 0.88 vs. 1.18 to 1.25) reflects lower baseline demand and the
small number of busy days (7 and 21). Because 91.91% of matched rows fall in the 22 to 30
day bin and zero-history chargers are excluded, RQ2 measures sparse recent history at forecast
time, not true cold-start deployment. These findings apply specifically to weekday adjustments.
Shared models such as LightGBM may still benefit from learning across devices while adapting
to individual usage histories.
6
```

## Page 8

```text
2.3
RQ3: Busy-Day Shortfalls, Sensitivity, and Coverage
2.3.1
Introduction
Even with low RMSE across the network, forecasts can fall well short on peak days, when
operators have to prioritise congestion and faults. Without live receipt logs, model rankings
must also be tested against reporting delays and stricter inferred-zero rules.
2.3.2
Approach
In
src/models/v21/benchmark.py
[
10
], we classify a day as busy when
(about the
90th percentile; 3,585 of 39,512 September rows, 9.07%). We track busy-day RMSE and the
underprediction rate (
). A forecast of 5.0 for 6 actual starts counts as an underprediction
but still triggers a 4-start alert. We evaluated reporting sensitivity on 36,085 September device-
days shared across five runs, including the daily baseline, two restricted training durations (30
and 90 days), the conservative zero policy (withholding 31,091 ambiguous zeros panel-wide;
1,537 in September) and monthly reporting (day-2 lag). Table
7
presents the three scenarios
using all available training data. A Poisson ablation removes one feature group at a time. A
scatter plot shows the trade-off between underprediction and error, and a dot plot shows how
ranking changes across delivery scenarios.
2.3.3
Analysis
Tables
6
and
7
and Figure
4
present the busy-day trade-offs and delivery sensitivity.
Model (90-day) Busy RMSE
Underpredicted
Underpredicted days Overall bias
LightGBM
{lightgbm.busy_rmse}
{lightgbm.under}
{lightgbm.count}
Categorical Ridge
{ridge_weekday.busy_rmse}
{ridge_weekday.under}
{ridge_weekday.count}
Shared Poisson
{poisson.busy_rmse}
{poisson.under}
{poisson.count}
Mean-7
{mean7.busy_rmse}
{mean7.under}
{mean7.count}
Lag-7
{lag7.busy_rmse}
{lag7.under}
{lag7.count}
Table 6.
RQ3 busy-day performance under the daily baseline (
,
; 90-day features) [
8
].
Model (90-day)
Daily baseline
Daily conservative
Monthly report
LightGBM
{lightgbm.all}
{lightgbm.conservative}
{lightgbm.monthly}
Categorical Ridge
{ridge_weekday.all}
{ridge_weekday.conservative}
{ridge_weekday.monthly}
Shared Poisson
{poisson.all}
{poisson.conservative}
{poisson.monthly}
Table 7.
September RMSE sensitivity on common keys (
; 90-day features) [
8
].
Of the 90-day models selected on the validation set, LightGBM had the lowest busy-day RMSE
(2.5900) yet underpredicted 2,991 of 3,585 busy days (83.43%). The 30-day LightGBM per-
formed slightly better on busy days (RMSE 2.5740; 82.76% underprediction), but we keep the
90-day model because it was selected on July RMSE (1.1462 vs. 1.1508). Lag-7 underpredicted
least often (68.93%), but its forecasts were noisier and less accurate overall. Its busy-day RMSE
(3.1396) was 21.2% higher than LightGBM’s. Withholding 1,537 ambiguous zeros had little
effect on RMSE (LightGBM: 1.1525 to 1.1522). Under monthly delay, however, LightGBM’s
RMSE rose 10.8% to 1.2769, trailing Categorical Ridge (1.2452) and Shared Poisson (1.2545).
For Poisson, RMSE rose most when we removed exact lags (+0.0086) or 90-day rolling sum-
maries (+0.0074). Removing ticket and uptime features slightly reduced RMSE (
).
7
```

## Page 9

```text
Figure 4.
RQ3 diagnostics: (a) underprediction rate vs. busy-day RMSE (open circle: 30-day LightGBM);
(b) common-key RMSE, stable under conservative zeros but with a ranking flip under monthly delay [
8
].
Figure 5.
September activity tiers and LightGBM RMSE (90-day daily-feed model). Activity is based on
the mean starts per usable day in the preceding 30 calendar days; the tiers partition the 39,512 matched
rows [
8
].
Figure
5
shows how much errors vary across the network. The active tier accounts for less than
one-fifth of the matched days but has markedly larger errors than the quiet tier.
2.3.4
Discussion
Forecasts of the conditional mean tend towards typical usage, so actual peaks often exceed
. Operators should avoid treating these forecasts as capacity limits. The underprediction rate
alone (Figure
4
a) would wrongly favour noisy lags. Although LightGBM achieved the best over-
all RMSE under simulated daily delivery, Categorical Ridge performed better on the common
September sample under monthly reporting. Further evaluation across multiple months is needed
before recommending either model for delayed data. Forecast coverage of 39.71% (49,399 of
124,410 candidate days; 39,512 matched evaluation rows across 1,429 devices) limits our con-
clusions to sufficiently observed chargers.
8
```

## Page 10

```text
3
Conclusions, Recommendations, and Limitations
ChargeCast forecasts next-day EV starts using records available at each cutoff. In RQ1, 90-day
LightGBM cut RMSE by 8.14% versus Mean-7 on the simulated daily feed. In RQ2, local week-
day offsets beat shared offsets in all six configurations and every history bin. In RQ3, LightGBM
had the lowest busy-day RMSE among 90-day models yet underpredicted 83.43% of busy days.
With monthly reports, Categorical Ridge did better on common keys.
•
Recommendations:
Use LightGBM for verified daily feeds and test Categorical Ridge for
delayed reports. Flag forecasts with too little history as unavailable. Pair mean forecasts with
quantile models [
14
] or busy-day classifiers.
•
Limitations:
We simulated daily data delivery and seven-day monitoring because actual re-
ceipt timestamps were unavailable. The main test used only September 2026 data, already
examined during earlier development. The 90-day model generated forecasts for 39.71% of
candidate device-days, but matched evaluation covered only 31.76% of all candidates. De-
vices with incomplete histories may behave differently from those evaluated. The conserva-
tive zero policy partly relies on retrospectively determined observation boundaries, limiting
its real-time interpretation. Missing unique session IDs and discrepancies in earlier reports
remain sources of uncertainty.
•
Future work:
Log actual receipt times, evaluate prospectively, test calibrated busy-day alerts
and study devices without history.
4
Data Science Lifecycle Reflection and Reproducibility
Table
8
maps the seven phases. We learned to agree on data availability and cutoffs before
comparing models.
Lifecycle phase
Key action in ChargeCast
Primary lesson
1. Problem definition Defined the next-day conditional mean and
three RQs.
Separate starts from unmet
demand.
2. Data acquisition
Assembled 52 CPS workbooks (4 sources) with
manifests.
Capture receipt times and
licensing early.
3. Cleaning and prep. Composite deduplication (1,063,079 kept),
union IDs, gap masks.
Avoid survivorship filters and
zero-fills.
4. EDA
Audited missingness (53.8%), zero mix,
October to November drop.
Check denominator shifts first.
5. Modelling
Matched baselines, Ridge, Poisson (A),
LightGBM (B), offsets.
Lock identical keys and cutoffs.
6. Visualisation
Charts for error, pooling, busy days, and delay. Pair RMSE with coverage and tail
bias.
7. Pilot and deployment Released CLI checks, EDA notebook, and
Streamlit app.
Distinguish replay from live
feeds.
Table 8.
Execution of the seven-phase Data Science Lifecycle in ChargeCast.
Working Pilot and Reproducibility.
From the cloned repository root (Python 3.12), inspect the
EDA notebook, verify summary tables and launch the pilot [
5
]:
python -m pip install -r requirements.txt "notebook>=7,<8"
python -m notebook notebooks/ChargeCast_EDA.ipynb
python -m src.models.v21.research_summary --check
python -m streamlit run app.py
For a full local replay, see Section
1.3
.
Report Generation.
The repository contains the Markdown source, figures and layouts.
After installing the project dependencies, run the command
python report/build.py
from the repository root to rebuild the PDF using the published benchmark tables.
9
```

## Page 11

```text
5
Team Contribution Statement
Dang Tuan Minh coordinated the team and led the work on benchmark integration, the shared
evaluation runner and final verification. Consistent with the repository [
5
],
Group A
denotes
Poisson regression and
Group B
denotes LightGBM. Table
9
records each member’s stated
deliverables and repository modules.
Member (Student ID)
Role
Primary deliverables and repository modules
Dang Tuan Minh
V202502188 (
Datumi07
)
Lead and
Integration
Coordinated dataset audit, publication-aware protocol,
shared runner (
alignment.py
), Ridge and baseline
benchmarks, supplemental Hurdle Ridge, EDA notebook,
and final dashboard verification.
Nguyen Quy Tu
V202502163 (
EnTeeKiu
)
Group A
(Poisson)
Built and tested the original rolling Poisson forecasting
pipeline and evaluation checks, informing the
publication-safe rolling control replay
(
legacy_replay.py
).
Bui Anh Minh
V202502451 (
aminh2601
)
Group A
(Poisson)
Implemented the fixed-origin Shared Poisson model
(
poisson.py
), categorical weekday encoding
(
weekday_features
), label-availability timing fix, and
training-duration comparison (PR #20).
Nguyen Dinh Nam Khanh
V202502768
(
kaiserndn1166
)
Group B
(LightGBM)
Implemented and tested Shared LightGBM (
lightgbm.py
,
test_v21_lightgbm.py
); built the Streamlit replay
dashboard and near-threshold rounding tests (
app.py
,
device_brief.py
; PR #19, PR #21).
Ngo Van Thang
V202502237
(
thang212007
)
Group B
(LightGBM) and
Report
Developed initial LightGBM training, tuning, evaluation,
and leakage-verification scripts (PR #4); led Phase 2 report
authoring, visualisations, and the LaTeX report build.
Table 9.
Individual roles and repository deliverables across ChargeCast [
5
].
Workflow Integration and Quality Assurance.
Group A (rolling Poisson) and Group B (Light-
GBM) worked in parallel to establish the first baselines and check for data leakage. To integrate
the benchmark, we froze the panel from all four sources and aligned every output to the same
device-day keys. We tuned hyperparameters using only July labels available on 1 September
and checked every published CSV aggregate against the tables, figures and dashboard.
Academic Integrity and Use of Generative AI.
In line with repository development notes [
6
],
team members used generative AI tools (including coding assistants such as Codex) to brain-
storm checks, refactor code, draft test scaffolding, write documentation and refine the academic
prose and LaTeX formatting. The published benchmark figures are checked against the released
repository aggregates. Team members remain responsible for reviewing the final submission
and ensuring its accuracy and compliance with course policy.
10
```

## Page 12

```text
6
Individual Reflections
6.1
Dang Tuan Minh (V202502188): Project Lead and Integration
I led the move from our initial benchmark to the corrected protocol that accounts for publication
dates. I brought the models from Groups A and B together in a shared evaluation runner (
src/
models/v21/alignment.py
). I also audited the data, ran Ridge and the historical baselines,
tested Hurdle Ridge as a supplementary model, prepared the reproducible EDA notebook and
verified the final dashboard.
The hardest part was working out why the groups could get different RMSE scores even with
the same split dates. Our original filter used future monthly files to decide which devices to
include. August labels also arrived on 2 September, a day after our 1 September refit. We checked
eligibility at each cutoff and limited model selection to the 42,370 published July rows. That
removed the leakage and gave every model the same 39,512 September test keys.
I learned to keep two timestamps for each session, one for when it happened and another for
when its record became available. I gained experience with reproducible validation, manifest
hashing and automated testing. Reconciling our scripts late in the project also taught me how
much time we could save by documenting shared assumptions early. On future projects, I would
lock a dataset version, feature manifest, selection cutoff, and acceptance tests before assigning
model tasks.
6.2
Nguyen Quy Tu (V202502163): Group A (Rolling Poisson)
In Group A, I wrote the original rolling Poisson pipeline, evaluation routine and unit tests. I es-
timated weekday adjustments for each device using a smoothed baseline of recent activity and
checked how the model behaved when records were incomplete. Those scripts later formed the
basis for the publication-safe rolling control replay (
legacy_replay.py
) in the final bench-
mark.
I spent the most time deciding how to handle days with no recorded sessions. Filling a gap
with zero lowered the activity estimate before I even applied the weekday multipliers. If I left
unknown days out, some devices had very few observations for each weekday. During the timing
audit, I also found that with monthly reporting delays, an entire seven-day window could pass
without a single published label for those days.
I now understand better how to smooth counts, why estimates for sparse groups shrink towards
one and how missing observations differ from true zero demand. Working alongside another
modelling group taught me to write explicit tests and keep assumptions visible so others can
audit them. Next time, I would agree on concrete edge-case fixtures (such as missing weeks and
delayed workbooks) before model fitting and log every fallback rate automatically.
11
```

## Page 13

```text
6.3
Bui Anh Minh (V202502451): Group A (Shared Poisson and Timing)
In Group A, I worked on the fixed-origin Shared Poisson regression model (
src/models/v21/p
oisson.py
), categorical weekday feature engineering, and validation timing checks integrated
via PR #20. For the published training-duration comparison, I examined how limiting training
to 30 or 90 published days affected accuracy independently of the feature lookback window.
I found that one-hot encoding sometimes produced different columns across splits. This hap-
pened when weekday values arrived as floating-point numbers or when a split had no obser-
vations for certain weekdays. Fixing the categorical domain explicitly to integers 0 through 6
inside
weekday_features
and adding
test_loader_float_weekdays
prevented silent fea-
ture misalignment. We also had to change the validation and refit boundaries because August
labels were unavailable for hyperparameter tuning on 1 September.
I saw how much preprocessing affects count models, especially when applying log transforms
to skewed counts while keeping missingness flags binary. I was surprised that local offsets beat
pooled factors in all six controlled tests. That result reminded me to report what we observed
even when it went against my expectations. In future team projects, I would define strict schema
checks and publication cutoffs before training starts and pair every feature helper with unit tests
immediately.
6.4
Nguyen Dinh Nam Khanh (V202502768): Group B (LightGBM and Dashboard)
Within Group B, I implemented and tested the Shared LightGBM estimator (
src/models/v21
/lightgbm.py
, PR #19) and built the interactive Streamlit historical replay dashboard (
app.py
,
src/device_brief.py
, PR #21). I wanted the model to handle incomplete histories reliably
and the dashboard to make the benchmark results useful to operators.
LightGBM needed to distinguish genuine zeros from gaps in the records. I kept the frozen
pipeline’s missingness indicators, let LightGBM handle missing numeric values directly and
checked for finite predictions in
test_v21_lightgbm.py
to preserve that distinction without
distorting splits. While writing the dashboard’s busy-day explanations, I noticed that rounding to
two decimal places could display a forecast just below the four-start threshold, such as 3.998, as
“4.00,” misleading users about whether an alert fired. I adjusted the formatting near the threshold
and added regression tests to keep the display consistent with the exact alert rule.
Building the dashboard made me look more closely at what an RMSE of 1.1421 meant for
operators. The model still underpredicted 83.43% of busy days. I got better at testing Python
code, designing interfaces and explaining the assumptions behind the forecasts. Next time, I
would establish metric definitions, display precision rules, and forecast-file checksum contracts
with the modelling team before building dashboard views.
12
```

## Page 14

```text
6.5
Ngo Van Thang (V202502237): Group B (LightGBM and Report)
As a member of Group B, I contributed LightGBM training, hyperparameter tuning, matched
evaluation, and temporal leakage-verification scripts during the initial benchmark study (PR
#4). In Phase 2, I led the writing and organisation of this report, created the vector figures in
Matplotlib and prepared the LaTeX build on Overleaf.
The hardest part of writing the report was keeping track of which results belonged to which run.
Earlier runs reused the name “LightGBM” for both the standalone four-configuration grid and
the integrated three-configuration release benchmark, and reported scores on differing sample
sizes (39,512 matched September rows for the primary comparison versus 36,085 common keys
for delivery-delay sensitivity). I checked every table, figure and team contribution entry against
the published benchmark CSV files and corrected inconsistent figures and outdated dashboard
descriptions.
Auditing the experiments taught me to distinguish the feature lookback window from the training
period and to read busy-day RMSE alongside the underprediction rate. I also learned to explain
what each metric tells the reader about the forecasts. Next time, I would maintain a single shared
experiment registry from week one (logging parameter grid, cutoff date, and evaluation sample
size) to streamline reporting and dashboard integration.
13
```

## Page 15

```text
References
[1]
Y. Dai and B. Shi (2026). Multi-source spatio-temporal model for station-level electric vehicle
charging demand forecasting.
Pervasive and Mobile Computing
, 102251.
doi:10.1016/j.pmcj.2026.102251
.
[2]
W. Zheng and D.-H. Lee (2025). The spatio-temporal relationship between electric vehicle
charging demand and land use: Insights from Chinese metropolitan areas.
Journal of Transport
Geography
, 129, 104421.
doi:10.1016/j.jtrangeo.2025.104421
.
[3]
K. E. Bouwman and J. P. A. M. Jacobs (2011). Forecasting with real-time macroeconomic data:
The ragged-edge problem and revisions.
Journal of Macroeconomics
, 33(4), 784–792.
doi:10.1016/j.jmacro.2011.04.002
.
[4]
ChargePlace Scotland (2025–2026). Monthly charge point performance reports and session
exports.
Monthly reports
.
[5]
ChargeCast Project Team (2026). ChargeCast: Publication-aware EV charging session forecasting.
Repository snapshot
090486c
.
GitHub
.
[6]
ChargeCast Project Team (2026). Dataset freeze specification and forecasting audit.
Dataset
lifecycle
;
timing and evaluation
.
[7]
ChargeCast Project Team (2026). Exploratory data analysis notebook.
ChargeCast EDA
.
[8]
ChargeCast Project Team (2026). Published benchmark results, research findings and sensitivity
comparisons.
Released tables
.
[9]
R. J. Hyndman and G. Athanasopoulos (2021).
Forecasting: Principles and Practice
, 3rd ed.
OTexts.
Online textbook
.
[10]
ChargeCast Project Team (2026). Model implementations, benchmark runner and Streamlit replay
dashboard.
Forecasting code
;
dashboard
.
[11]
A. E. Hoerl and R. W. Kennard (1970). Ridge regression: Biased estimation for nonorthogonal
problems.
Technometrics
, 12(1), 55–67.
[12]
A. C. Cameron and P. K. Trivedi (2013).
Regression Analysis of Count Data
, 2nd ed. Cambridge
University Press.
[13]
G. Ke et al. (2017). LightGBM: A highly efficient gradient boosting decision tree.
Advances in
Neural Information Processing Systems
, 30, 3146–3154.
[14]
R. Koenker and G. Bassett (1978). Regression quantiles.
Econometrica
, 46(1), 33–50.
14
```

## Page 16

```text
7
Bonus Challenge: Interactive Streamlit Forecasting Application
Operators can use the Streamlit pilot to replay historical forecasts from the published benchmark.
The app uses Altair for charts, checks file integrity and guards against misleading coverage and
rounding [
10
].
Figure 6.
Overview captured from the cloned repository (snapshot
090486c
) with 90-day LightGBM
selected. No local forecast files were verified in this session; the screen shows published aggregates, not
live demand. The dashboard’s Ridge denotes the numeric-weekday baseline, distinct from Categorical
Ridge in RQ1.
Application views.
•
Overview:
Matched devices, device-days, RMSE, MAE, baseline improvement and busy-
day comparison.
•
Model Comparison:
Compare six methods and two feature windows, with CSV export.
Hurdle Ridge is supplementary.
•
Error Analysis:
Distinguishes underprediction from missed four-start alerts and reports
bias.
•
Device Explorer and Network Insights:
With verified local replay files, show individual
forecasts and network trends with missing observations kept blank.
Reliability and testing.
The app checks SHA-256 file hashes, keys and actuals before showing
individual forecasts. If verification fails, users can still view published summaries. The display
keeps values such as 3.998 visibly below the four-start threshold. Tests cover fallback and round-
ing. Launch the aggregate pilot using Section 4; replay commands are in Section 1.3.
Contributions.
Nguyen Dinh Nam Khanh built the interface, charts and display tests; Dang
Tuan Minh added consistency checks, CSV fallback and regression tests; Bui Anh Minh, Nguyen
Quy Tu and Ngo Van Thang supplied model outputs and documentation.
15
```
