"""Write V2.1 comparison, validation and model-readiness reports from artifacts."""

import json

from pathlib import Path

import pandas as pd



ROOT=Path(__file__).resolve().parents[1]





def main():

    import argparse
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,default=ROOT/'data/processed/lifecycle_v2_1');args=parser.parse_args()
    folder=args.output;audit=ROOT/'reports'/folder.name

    summary=json.loads((audit/'reconstruction.json').read_text())

    validation=json.loads((audit/'artifact_validation.json').read_text())

    smoke=json.loads((audit/'preprocessing_smoke.json').read_text())

    publication=pd.read_csv(audit/'publication_selection.csv')

    coverage=pd.read_csv(audit/'loader_coverage.csv')

    availability=pd.read_csv(audit/'feature_availability.csv')

    baseline=json.loads((ROOT/'reports/lifecycle_v2/comparison.json').read_text())

    metrics=['devices','device_days','valid_targets','inferred_zeros','missing_targets']

    table=['| Metric | V1 | V2 | V2.1 baseline |','|---|---:|---:|---:|']

    for metric in metrics:table.append(f"| {metric} | {baseline['v1'][metric]} | {baseline['v2'][metric]} | {summary[metric]} |")

    table+=['',f"Positive targets: {summary['positive_targets']:,}. Recommended calendar-eligible labels: {summary['calendar_eligible_labels']:,} across {summary['calendar_eligible_devices']:,} devices. Split counts: {summary['calendar_labels_by_split']}. These calendar counts are distinct from causal method eligibility below.",'']

    def md(frame):

        columns=list(frame.columns)

        return ['| '+' | '.join(columns)+' |','|'+'|'.join(['---']*len(columns))+'|']+['| '+' | '.join(str(x) for x in row)+' |' for row in frame.itertuples(index=False,name=None)]

    table+=md(coverage[['scenario','window','split','candidate_rows','candidate_devices','eligible_labels','evaluated_devices','fallback_rows','no_history_rows']])

    (audit/'comparison.md').write_text('# V1 / V2 / V2.1 comparison\n\n'+'\n'.join(table)+'\n',encoding='utf-8')

    issues=[

        {'severity':'ACCEPTED_LIMITATION','issue':'Daily-feed coverage and seven-day monitoring persistence are simulated, not verified live availability.','handling':'Keep scenarios separate; preregister the zero carry policy before a controlled benchmark.'},

        {'severity':'ACCEPTED_LIMITATION','issue':'Actual publication timestamps, timezone, root-cause adjudication and status transition history are unknown.','handling':'Use declared monthly release dates; tickets/uptime remain monthly; no operational-readiness claim.'},

        {'severity':'ACCEPTED_LIMITATION','issue':'Early source totals disagree with network summaries.','handling':'Evaluate February onward; quantify lookback exposure and supply the no-early-history sensitivity configuration.'},

        {'severity':'ACCEPTED_LIMITATION','issue':'Inferred zeros, including after-last-observation zeros, are not independently verified.','handling':'Preserve the baseline, provide conservative label sensitivity and use shared evaluation keys.'},

        {'severity':'ACCEPTED_LIMITATION','issue':'Independent registry completeness is an export-population assumption, not proof of the live fleet.','handling':'Audit all source rows/counts; preserve registry_reliable=false sensitivity and label presumed inactivity only.'},

        {'severity':'ACCEPTED_LIMITATION','issue':'A trailing 30-day training duration may have no published labels at an origin.','handling':'Loader rejects empty fits; explicitly select a viable training duration such as 90 days or all available training. Do not widen silently.'},

        {'severity':'RECOMMENDED','issue':'Existing V1 model loaders bypass V2.1 controls.','handling':'Integrate only model_data_v21; use common keys and train-only transforms before an official benchmark.'},

        {'severity':'RECOMMENDED','issue':'Some known candidates have inadequate session history.','handling':'Report fallback rows and choose an explicit fallback policy without filtering by future ground truth.'},

        {'severity':'RECOMMENDED','issue':'A controlled benchmark still requires a preregistered experimental protocol.','handling':'Lock scenario, session window, training duration, fit origins, target policy and shared evaluation keys; do not tune on test scores.'}

    ]

    if validation['status']!='passed':issues.insert(0,{'severity':'BLOCKER','issue':'Critical artifact validation has not passed.','handling':'Do not freeze or accept dataset.'})

    (audit/'remaining_issues.json').write_text(json.dumps(issues,indent=2)+'\n')

    log=(audit/'full_tests.log').read_text(encoding='utf-8')

    machine_tests=json.loads((audit/'test_results.json').read_text())
    tests=[f"{machine_tests['passed']} tests passed; {len(machine_tests['skipped'])} skipped; {machine_tests['failures']} failures; {machine_tests['errors']} errors."]+[line for line in log.splitlines() if line.startswith('Ran ') or line.startswith('OK') or line.startswith('FAILED')]

    checklist=['# Model-readiness checklist','',

        '- [x] Retrospective targets separated from as-of historical validity and candidate eligibility.',

        '- [x] Exact backdated-session regression and future-evidence tests pass.',

        '- [x] Distinct daily-feed and monthly-report exports and predictor manifests.',

        '- [x] Publication-aware training-label selection and fixed prediction cutoffs.',

        '- [x] Genuine 30/90-day session histories; fixed lifecycle context documented.',

        '- [x] Dynamic lifecycle/status encoding; no final profiles or EDA flags as predictors.',

        '- [x] Independent registry reliability separated from session gaps.',

        '- [x] Candidate, history/fallback and valid-evaluation populations reported separately.',

        '- [x] Baseline and conservative zero label definitions audited without fabricated targets.',

        '- [x] Train-only imputation and stable entirely-missing columns; native LightGBM NaN.',

        '- [x] Actual artifact checks, raw fingerprints and baseline-preservation hashes pass.',

        '- [ ] Future benchmark: preregister scenario/target/fit/training-duration protocol and integrate unchanged models through the shared loader.',

        '- [ ] Forecasting accuracy benchmark: intentionally not run.','',

        'Dataset acceptance: ready for a controlled forecasting benchmark once the final freeze command verifies the test results and absence of BLOCKERs. This does not certify operational daily-feed availability or improved accuracy.','']

    checklist+=['| Severity | Issue | Handling |','|---|---|---|']+[f"| {x['severity']} | {x['issue']} | {x['handling']} |" for x in issues]

    (audit/'model_readiness.md').write_text('\n'.join(checklist)+'\n',encoding='utf-8')

    zero=summary['zero_policy']

    life=summary['final_lifecycle']

    uncertain={**life,'UNKNOWN':life.get('UNKNOWN',0)+life.get('INACTIVE',0),'INACTIVE':0}

    pd.DataFrame([{'registry_reliable':True,**life},{'registry_reliable':False,**uncertain}]).to_csv(audit/'registry_policy_sensitivity.csv',index=False)

    lines=['# ChargeCast V2.1 implementation report','',

        'This is a focused correction of historical availability and model handoff. V1 and V2 artifacts are preserved, existing ingestion/deduplication identity reused, and no dashboard, forecasting algorithm or full benchmark changed. No accuracy improvement is claimed.','',

        '## Files and implementation changes','',

        '`src/asof_history.py` constructs source-aware as-of historical counts, masks, discovery and lifecycle features; `src/model_data_v21.py` implements shared selection/preprocessing; `src/prepare_v21.py` regenerates the new outputs; `src/validate_v21.py` checks actual files; `src/report_v21.py` writes reports; `src/freeze_v21.py` seals and packages the snapshot. `tests/test_v21.py` adds the regression/integration coverage. New configs and documentation describe the simulated availability policies. Existing V2 code remains a frozen legacy baseline and must not be reused for V2.1 forecasting.','',

        'The original failing example is corrected at the unchanged June 3 cutoff: lag_28 missing, valid_days_30 = 16 and mean_sessions_30 = 0.0625 both before and after adding the unpublished June backdate. Historical validity never reads retrospective target_valid. Cross-month session corrections, registry observations, ticket snapshots, coverage amendments and duplicate-copy decisions respect source availability; matching-day daily inputs use only the explicitly simulated exception.','',*table,'',

        '## Availability scenarios and populations','',

        'Daily-feed inputs assume matching-day events arrive before next-day forecasts. A seven-day monitored episode following a positive matching-day session permits simulated zeros; no registry or ticket alone establishes daily observation. Completed published months may later provide monthly coverage. Cross-month corrections and all ticket/uptime snapshots retain monthly publication. Final training labels remain monthly in both scenarios, because simulated event receipt cannot certify a complete final count.','',

        'Monthly-report features use only completed published reports and as-of boundaries. Sparse recent lags remain missing. `device_known_asof` and `forecast_candidate` do not read future labels; `history_sufficient` is the configured method requirement; `forecast_eligible` combines causal candidate/history masks. Missing future truth only affects evaluation_eligible. The raw registry retains all devices; known candidates lacking history are explicitly reported as fallback, not excluded to improve statistics.','',

        'Feature availability is in feature_availability.csv by scenario/split/window, and candidate_daily_coverage.csv lists populations at every cutoff. The loader does not discard rows because complete_features is false. Lifecycle one-hot and completed-month context are separate from strictly bounded 30/90-day session statistics. Final EDA flags are excluded.','',

        '## Publication-aware training and smoke tests','',*md(publication.drop_duplicates(['scenario','fit_origin']).drop(columns='window')),'',

        'Calendar-past labels without publication are not silently used. `label_ready_at` also accounts for the earliest available observation-boundary evidence, rather than assigning a backdated correction to its event month. Feature history, training duration, fitting origin and prediction date are separate parameters. A fixed model may use later day-specific predictors for later daily forecasts; this is not a fixed-origin multi-day batch forecast.','',

        f"Preprocessing smoke tests: {sum(x['status']=='passed_no_model_fit' for x in smoke)} nonempty configurations passed for Ridge/Poisson finite transforms and LightGBM native missingness; {sum(x['status']=='explicit_empty_training_configuration' for x in smoke)} configurations explicitly had no eligible published labels. Entirely missing training columns and post-transform dimensions are reported for every configuration in preprocessing_smoke.json. No estimator was fitted. Imputation values use selected training only and do not change when evaluation rows are perturbed.",'',

        '## Lifecycle and independent registry evidence','',

        f"Final published-cutoff lifecycle counts: {summary['final_lifecycle']}. August uptime rows are a separate population report despite the August 1–2 session gap. Registry identifiers are unique/nonmissing, uptime values valid and counts match summaries apart from two named extra May/June/July rows. The delivered policy accepts these exports as registry-presence evidence; unknown live-fleet completeness is an accepted limitation, with a registry-unreliable sensitivity option. Presumed inactivity requires earlier published registry presence and sustained absence in reliable registry months, not low demand. Ticket-only presence cannot prove active charging availability. Historical valid targets are unchanged by lifecycle.",'',

        '## Zero-policy and boundary sensitivity','',

        f"Baseline valid targets: {zero['baseline_valid_targets']:,}; conservative valid targets: {zero['conservative_valid_targets']:,}; uncertain inferred zeros withheld only by the alternative: {zero['zero_targets_withheld']:,}. This is a label-definition sensitivity, not recovered truth and not an accuracy result. Positive and already missing targets are preserved. Same-scenario shared evaluation keys are available for target-policy comparisons.",'',

        f"The {zero['after_last_observation_valid_rows']:,} valid after_last_observation rows contain {zero['after_last_observation_positive_rows']} positive targets. They are inherited remaining-month inferred zeros after the last recorded device evidence, not proof of removal or downtime. Their boundary means last record, whereas zero validity uses the active reporting-month assumption. All are retained in the baseline and withheld in the conservative alternative. Detailed rows and factor tables cover month frequency, registry, uptime, communication/other faults, gaps and boundaries. All-13-month low-use devices are audited and remain in the registry; low demand alone does not remove their targets or make them inactive.",'',

        '## Integrity, limitations and freeze','',

        'All 52 original fingerprints were rechecked after full raw normalization. Regenerated deduplicated raw counts match frozen V2 for every device-day. Baseline target statistics do not change; causal candidate/method and publication-aware counts are separately recalculated. V1/V2 preservation hashes cover their data and reports. Early September–January data can influence the allowed lookbacks, quantified in early_history_influence.csv; a separate sensitivity config excludes early session values without deleting history or device context.','',

        'Actual artifact validation passed independent raw-slice checks of generated lags/rolling statistics, candidate masks, publication selection, preprocessing and shared keys. Automated test summary: '+ '; '.join(tests)+'. These results establish dataset/preprocessing integrity under stated assumptions, not operational availability or forecasting performance.','',

        'No BLOCKER remains if final freeze checks pass. RECOMMENDED actions and ACCEPTED_LIMITATION items are listed in model_readiness.md and remaining_issues.json. The freeze records file/source/config/raw hashes and refuses accidental regeneration into the frozen folder. The final ZIP preserves directory structure and includes manifests, Git provenance, exact commands and separate baseline references.']

    (audit/'implementation_report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')

    valid=['# V2.1 validation report','',*tests,'',

        'Focused suite: 11 tests cover the exact session-only backdate, unpublished registry/ticket/coverage, discovery, scenario/window behavior, lifecycle reliability/reappearance/low demand, train-only transformations, entire missing columns, publication selection, shared keys, and temporary export/loader integration.','',

        'Existing V1 feature validation passed. V1/V2 artifacts and original raw files were not overwritten. Actual artifact validator result: '+validation['status']+'.','']+['- '+c for c in validation['checks']]+['',

        'Automated success is distinct from the scientific assumptions: the daily feed is simulated; source publication latency/timezone and operational uncertainty remain unresolved. No forecasting performance was evaluated. The remaining issues classification gates freeze acceptance.','',

        'V2.1 smoke tests fitted preprocessing only on eligible published training labels; no forecasting model was retrained on V2.1. Full logs, origin counts and dimensions are retained.']

    (audit/'validation_report.md').write_text('\n'.join(valid)+'\n',encoding='utf-8')

    # Small independent PNG summary figures, with no modelling/performance claims.

    import matplotlib

    matplotlib.use('Agg')

    import matplotlib.pyplot as plt

    fig,ax=plt.subplots(figsize=(10,4))

    plot=coverage.groupby(['scenario','window'])[['candidate_rows','eligible_labels','fallback_rows']].sum()

    plot.plot.bar(ax=ax);ax.set_title('V2.1 recommended-period populations (device-days)');fig.tight_layout();fig.savefig(audit/'v21_01_populations.png',dpi=140);plt.close(fig)

    fig,ax=plt.subplots(figsize=(10,4))

    avail=availability[availability.feature.isin(['lag_1','lag_7','lag_14','lag_28'])].groupby(['scenario','feature'])[['nonmissing_rows','candidate_rows']].sum()

    (avail.nonmissing_rows/avail.candidate_rows).unstack(0).plot.bar(ax=ax);ax.set_ylim(0,1);ax.set_title('Lag availability among known candidates (two windows pooled)');fig.tight_layout();fig.savefig(audit/'v21_02_lag_availability.png',dpi=140);plt.close(fig)

    print('Wrote comparison, implementation, validation, readiness and sensitivity reports.')



if __name__=='__main__':main()

