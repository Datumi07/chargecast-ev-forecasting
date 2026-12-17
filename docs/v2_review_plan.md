# V2 review plan — working notes (AI-assisted brainstorming)

This branch is for review and experimentation, not a submission-ready replacement for V1. The team must independently implement, verify and document its work under the course AI policy. The V1 results and main branch remain unchanged.

## Dataset handoff

Product version: V2. Frozen dataset version: 2.1. Preserve the original internal path `data/processed/lifecycle_v2_1/` and freeze manifests; do not regenerate or rename them in place.

Source: https://chargeplacescotland.org/monthly-charge-point-performance/
The originals are publicly downloadable; permission for redistribution has not been verified. Share the existing archives within the team through authorized storage until redistribution is confirmed. Neither archive is included in this commit.

| Archive | SHA-256 |
|---|---|
| Data(2).zip | ad4c51ebe0d72f42e3fac782f3ddfb533cd0b0dbda96e3ed5ef7737689ab78cf |
| chargecast_v2_1_final_audit.zip | d72cc34c06371bc9f8bc19d39b9f3126b01ab6a81b98063f590af9782a96ec1c |

Frozen status in the supplied archive: READY_FOR_CONTROLLED_BENCHMARK. Not a certification of real-time availability or predictive accuracy. The daily-feed scenario is simulated. The monthly-report scenario uses delayed publication. Preserve baseline and conservative target definitions, missing targets, raw fingerprints and artifact hashes.

## Agreed benchmark design

- Next-day recorded session starts per device.
- Ridge, Poisson, LightGBM and two-stage Hurdle (Logistic Regression + conditional Ridge).
- Primary scenario daily_feed; secondary monthly_report. Feature lookback 30/90 days. Training duration: all eligible published history.
- Fixed validation fit at July 1, 2026; validation July–August. Fixed final fit at September 1; retrospective evaluation in September. Tune only on validation.
- Use the shared V2.1 loader after team review/integration. Fit imputation and scaling only on selected training data. Preserve missing labels. Clip negative count predictions, do not round expected counts.
- Compare identical device-date keys with RMSE, MAE, bias and busy-day RMSE (actual sessions >= 4). Report candidate and evaluation coverage separately; include naive historical baselines and compare V1 on matching keys with matching truth.
- For Hurdle: estimate P(Y>0 | X) on eligible labels, estimate E[Y | Y>0,X] on positive labels, then multiply probabilities by conditional means. No hard 0.5 threshold for expected counts.
- Group A: Poisson. Group B: LightGBM. Ridge and Hurdle: team lead or assigned member. Do not add clustering or other algorithms unless the team has a concrete need.
- After the primary benchmark, examine coverage/lifecycle/uptime/ticket ablations and conservative-zero sensitivity. Do not claim improved accuracy before results exist.

## Promotion gate

1. Verify archive hashes, review source and data rights, and check course AI rules.
2. Integrate reviewed V2.1 dataset/loader without overwriting V1.
3. Independently implement and test the model adapters.
4. Benchmark matched keys and coverage, document limitations and actual contributions.
5. Update README, reports and dashboard with verified results only.
6. Preserve V1 in a versioned tag/branch before retiring it from the default working tree. No history rewrite.

Large generated diagnostics and the full audit ZIP exceed the normal GitHub file limit. Use approved artifact storage or Git LFS if distribution is permitted. Avoid committing the entire audit archive over the repository.
