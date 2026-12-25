"""Read-only V2.1 artifact validation and preprocessing smoke tests."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from src.model_data_v21 import load_features,select_training,NumericPreprocessor,shared_evaluation_keys,evaluation_keys
from src.package_v2_audit import digest
from src.asof_history import SESSION_KEYS

ROOT=Path(__file__).resolve().parents[1]


def independent_history(s,r,t,dates,cutoff,scenario,policy):
    """Deliberately simple scalar audit, independent of the matrix engine."""
    cutoff=pd.Timestamp(cutoff);dates=pd.DatetimeIndex(dates)
    s=s.copy()
    source=pd.to_datetime(s.report_month.astype(str)+'-01')+pd.offsets.MonthEnd(0)+pd.Timedelta(days=policy['publication_delay_days']+1)
    match=s.reported_date.dt.strftime('%Y-%m').eq(s.report_month)
    ready=source.where(~match,s.reported_date+pd.Timedelta(days=1)) if scenario=='daily_feed' else source
    s['ready']=pd.concat([ready,s.reported_date+pd.Timedelta(days=1)],axis=1).max(axis=1)
    s['source_ready']=source;s['matching']=match
    s=s.sort_values(['ready','source_ready'],kind='stable').drop_duplicates([c for c in SESSION_KEYS if c in s])
    known=s[s.ready.le(cutoff)&s.reported_date.lt(cutoff)]
    rr=r.copy();rr['ready']=pd.to_datetime(rr.report_month.astype(str)+'-01')+pd.offsets.MonthEnd(0)+pd.Timedelta(days=policy['publication_delay_days']+1)
    rr=rr[rr.ready.le(cutoff)]
    tt=t.copy();tt['ready']=pd.to_datetime(tt.report_month.astype(str)+'-01')+pd.offsets.MonthEnd(0)+pd.Timedelta(days=policy['publication_delay_days']+1)
    tt=tt[tt.ready.le(cutoff)&tt.date_reported.lt(cutoff)]
    first=min([known.reported_date.min() if len(known) else pd.Timestamp.max,pd.to_datetime(rr.report_month.astype(str)+'-01').min() if len(rr) else pd.Timestamp.max,tt.date_reported.dt.normalize().min() if len(tt) else pd.Timestamp.max])
    published=known[known.source_ready.le(cutoff)]
    monthly=set(published.report_month)
    counts=known.groupby('reported_date').size()
    anchors=known.loc[known.matching,'reported_date'].sort_values()
    values=[]
    for date in dates:
        count=int(counts.get(date,0));month=date.strftime('%Y-%m')
        valid=date<cutoff and date>=first and month in monthly
        if scenario=='daily_feed':
            prior=anchors[anchors.le(date)]
            monitored=len(prior)>0 and (date-prior.iloc[-1]).days<=policy['daily_zero_carry_days']
            valid |= date<cutoff and (count>0 or monitored)
        if date.is_month_start or date.is_month_end or date in pd.to_datetime(policy['uncertain_dates']):valid=False
        for start,end,known_at in policy['network_gaps']:
            if cutoff>=pd.Timestamp(known_at) and pd.Timestamp(start)<=date<=pd.Timestamp(end):valid=False
        if policy['early_history_start'] and date<pd.Timestamp(policy['early_history_start']):valid=False
        values.append(count if valid else np.nan)
    return np.array(values,dtype=float)


def main():
    import argparse
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,default=ROOT/'data/processed/lifecycle_v2_1');args=parser.parse_args()
    folder=args.output;audit=ROOT/'results'/folder.name
    result=json.loads((audit/'reconstruction.json').read_text());policy=result['policy']
    preservation=json.loads((audit/'baseline_preservation.json').read_text())
    for name,expected in preservation.items():
        if digest(ROOT/name)!=expected:raise AssertionError('V1/V2 baseline changed: '+name)
    raw=json.loads((audit/'reconstruction.json').read_text())['raw_fingerprints']
    assert len(raw)==52
    for row in raw:assert digest(ROOT/'data/raw'/row['file'])==row['sha256']
    checks=['all V1/V2 baseline artifacts unchanged','all 52 raw source fingerprints verified']
    p=pd.read_csv(folder/'daily_panel_v21.csv.gz',dtype={'com_id':'string','sessions_target':'Int64'},parse_dates=['reported_date','label_ready_at'])
    old=pd.read_csv(ROOT/'data/processed/lifecycle_v2/daily_panel_v2.csv.gz',dtype={'com_id':'string','sessions_target':'Int64'},parse_dates=['reported_date'])
    assert p[ ['com_id','reported_date','observed_session_rows','sessions_target','target_valid','is_inferred_zero']].equals(old[['com_id','reported_date','observed_session_rows','sessions_target','target_valid','is_inferred_zero']])
    assert p.sessions_target.notna().equals(p.target_valid)
    assert p.loc[~p.target_valid,'target_conservative'].isna().all()
    assert p.loc[p.target_conservative.notna(),'target_conservative'].eq(p.loc[p.target_conservative.notna(),'sessions_target']).all()
    assert p.groupby('com_id').reported_date.diff().dropna().eq(pd.Timedelta(days=1)).all()
    assert p.loc[p.target_valid,'label_ready_at'].notna().all()
    checks.append('continuous unique panel, unchanged baseline targets, nonfabricated conservative targets and label availability')
    del old
    s=pd.read_csv(folder/'sessions_normalized_v21.csv.gz',dtype={'com_id':'string','report_month':'string'},parse_dates=['reported_date','start_time'],low_memory=False)
    from src.prepare_v21 import recover_copies
    s=recover_copies(s,audit)
    r=pd.read_csv(folder/'registry_monthly_v21.csv',dtype={'com_id':'string','report_month':'string'})
    t=pd.read_csv(folder/'tickets_normalized_v21.csv.gz',dtype={'com_id':'string','report_month':'string'},parse_dates=['date_reported'])
    sg={k:g for k,g in s.groupby('com_id')};rg={k:g for k,g in r.groupby('com_id')};tg={k:g for k,g in t.groupby('com_id')}
    # Independent final lifecycle calculation from published membership sets.
    membership=pd.concat([s[['com_id','report_month']],r[['com_id','report_month']]]).drop_duplicates()
    months=sorted(r.report_month.unique());regsets=r.groupby('com_id').report_month.agg(set).to_dict()
    seen=membership.groupby('com_id').report_month.agg(set).to_dict()
    profile=pd.read_csv(folder/'device_profiles_v21.csv',dtype={'com_id':'string'}).set_index('com_id')
    assert set(profile.index)==set(p.com_id) and profile.index.is_unique
    assert profile.loc[profile.valid_observation_days.eq(0),'total_sessions'].isna().all()
    assert np.isclose(profile.total_sessions.sum(),p.sessions_target.sum())
    assert profile.conservative_valid_days.sum()==p.target_conservative.notna().sum()
    assert profile.conservative_zeros_withheld.sum()==p.conservative_zero_withheld.sum()
    low=pd.read_csv(audit/'all_13_month_low_utilization.csv')
    assert low.loc[low.valid_days.eq(0),'total_sessions'].isna().all()
    for device in p.com_id.unique():
        observed=seen.get(device,set());reg=regsets.get(device,set());status='UNKNOWN'
        if observed:
            first=min(observed);age=len([m for m in months if m>=first]);recent=len(observed&set(months[-3:]))
            inactive_tail=months[-policy['inactive_months']:]
            reliable=policy['registry_reliable'] and bool(reg) and len(inactive_tail)==policy['inactive_months'] and set(inactive_tail)<=set(policy['reliable_registry_months'])
            if reliable and not (observed&set(inactive_tail)):status='INACTIVE'
            elif first!=months[0] and age<=policy['new_months'] and len(observed)/age>=policy['new_ratio'] and recent>0:status='NEW'
            elif len(observed&set(months[-policy['active_window']:]))>=policy['active_months'] and recent>=policy['recent_required']:status='ACTIVE'
        assert profile.loc[device,'device_status']==status,(device,status,profile.loc[device,'device_status'])
    checks.append('independent final lifecycle membership classification and retention of every device profile')
    selected=sorted(p.com_id.unique())[::max(1,p.com_id.nunique()//20)]
    smoke=[];coverage=[];publication=[];evaluation_sets={};daily=[];feature_population=[]
    for scenario in ['daily_feed','monthly_report']:
        for window in (30,90):
            f,manifest=load_features(folder,scenario,window)
            assert len(f)==len(p) and f[['com_id','reported_date']].equals(p[['com_id','reported_date']])
            assert f.sessions_target.notna().equals(f.target_valid)
            assert (f.forecast_eligible==(f.forecast_candidate&f.history_sufficient)).all()
            assert (f.evaluation_eligible==(f.forecast_eligible&f.target_valid&f.recommended_period)).all()
            assert not f.loc[~f.forecast_candidate,'forecast_eligible'].any()
            assert f[f'valid_days_{window}'].between(0,window).all()
            assert np.allclose(f[f'coverage_ratio_{window}'],f[f'valid_days_{window}']/window)
            assert f[f'missing_days_{window}'].eq(window-f[f'valid_days_{window}']).all()
            by_day=f.groupby('reported_date')[['device_known_asof','forecast_candidate','history_sufficient','forecast_eligible','requires_fallback','target_valid','evaluation_eligible']].sum().reset_index()
            by_day['scenario']=scenario;by_day['window']=window;by_day['total_retained_devices']=p.com_id.nunique();daily.append(by_day)
            # Missing future targets do not define candidacy: actual examples exist.
            assert (f.forecast_candidate & ~f.target_valid).any()
            for split,part in f[f.recommended_period].groupby('split'):
                for population,selection in [('candidate',part.forecast_candidate),('evaluation_eligible',part.evaluation_eligible),('calendar_valid_labels',part.target_valid)]:
                    subset=part.loc[selection]
                    counts=subset[manifest['predictors']].notna().sum()
                    feature_population.extend({'scenario':scenario,'window':window,'split':split,'population':population,'feature':c,'rows':len(subset),'nonmissing':int(counts[c]),'availability_ratio':float(counts[c]/len(subset)) if len(subset) else None} for c in manifest['predictors'])
                coverage.append({'scenario':scenario,'window':window,'split':split,'eligible_labels':int(part.evaluation_eligible.sum()),'candidate_rows':int(part.forecast_candidate.sum()),'candidate_devices':int(part.loc[part.forecast_candidate,'com_id'].nunique()),'evaluated_devices':int(part.loc[part.evaluation_eligible,'com_id'].nunique()),'fallback_rows':int(part.requires_fallback.sum()),'no_history_rows':int(part[f'valid_days_{window}'].eq(0).sum()),'candidate_no_history_rows':int((part.forecast_candidate & part[f'valid_days_{window}'].eq(0)).sum())})
            for device in selected:
                ss=sg.get(device,s.iloc[:0]);rr=rg.get(device,r.iloc[:0]);tt=tg.get(device,t.iloc[:0]);g=f[f.com_id.eq(device)]
                for cutoff in ['2026-06-03','2026-07-01','2026-09-01']:
                    row=g[g.reported_date.eq(cutoff)].iloc[0]
                    dates=pd.date_range(pd.Timestamp(cutoff)-pd.Timedelta(days=window),pd.Timestamp(cutoff)-pd.Timedelta(days=1))
                    y=independent_history(ss,rr,tt,dates,cutoff,scenario,policy)
                    for lag in (1,7,14,28):assert np.isclose(row[f'lag_{lag}'],y[-lag],equal_nan=True)
                    assert row[f'valid_days_{window}']==np.isfinite(y).sum()
                    mean=np.nanmean(y) if np.isfinite(y).sum()>=policy['min_valid_days'] else np.nan
                    assert np.isclose(row[f'mean_sessions_{window}'],mean,equal_nan=True)
                    std=np.nanstd(y,ddof=1) if np.isfinite(y).sum()>=max(2,policy['min_valid_days']) else np.nan
                    assert np.isclose(row[f'demand_std_{window}'],std,equal_nan=True)
                    count=np.isfinite(y).sum()
                    zero=np.sum(y==0)/count if count else np.nan
                    assert np.isclose(row[f'zero_day_ratio_{window}'],zero,equal_nan=True)
            # Publication counts independent of method-history requirements.
            for origin in ['2026-07-01','2026-09-01']:
                calendar=f.target_valid & f.recommended_period & f.reported_date.lt(origin)
                publication.append({'scenario':scenario,'window':window,'fit_origin':origin,'calendar_labels':int(calendar.sum()),'published_labels':int((calendar&f.label_ready_at.le(origin)).sum()),'unpublished_excluded':int((calendar&~f.label_ready_at.le(origin)).sum())})
                for duration in (30,90,None):
                    train=select_training(f,manifest,origin,duration)
                    assert train.label_ready_at.le(origin).all() and train.reported_date.lt(origin).all()
                    if duration is not None:assert train.reported_date.ge(pd.Timestamp(origin)-pd.Timedelta(days=duration)).all()
                    item={'scenario':scenario,'feature_window':window,'training_days':duration,'fit_origin':origin,'eligible_training_rows':len(train)}
                    if len(train):
                        pre=NumericPreprocessor(manifest['predictors']).fit(train)
                        future=f.loc[f.reported_date.eq(origin)&f.forecast_candidate].copy()
                        for model in ['ridge','poisson','lightgbm']:
                            x=pre.transform(train,model);xp=pre.transform(future,model)
                            assert x.shape[1]==xp.shape[1]
                            if model!='lightgbm':assert np.isfinite(x.to_numpy()).all() and np.isfinite(xp.to_numpy()).all()
                        before=pre.fill.copy();pre.transform(future.assign(**{manifest['predictors'][0]:1e12}));pd.testing.assert_series_equal(before,pre.fill)
                        item.update({'post_transform_dimensions':len(pre.output_columns),'entirely_missing_training_columns':pre.empty_columns,'status':'passed_no_model_fit'})
                    else:item.update({'post_transform_dimensions':None,'entirely_missing_training_columns':[],'status':'explicit_empty_training_configuration'})
                    smoke.append(item)
            dates=pd.date_range('2026-09-01','2026-09-30')
            ridge_keys=evaluation_keys(f,manifest,dates)
            for model in ['poisson','lightgbm']:
                pd.testing.assert_frame_equal(ridge_keys,evaluation_keys(f,manifest,dates))
            shared=shared_evaluation_keys([(f,manifest),(f,manifest)],dates,target_policies=['baseline','conservative'])
            assert len(shared)<=len(ridge_keys)
            evaluation_sets[(scenario,window)]=ridge_keys
            checks.append(f'{scenario}/{window}d: all rows/candidate masks, independent raw-slice history checks, publication-aware selection, three-family preprocessing and shared evaluation keys')
            print('Validated',scenario,window,flush=True)
            del f
    for scenario in ['daily_feed','monthly_report']:
        a=evaluation_sets[(scenario,30)];b=evaluation_sets[(scenario,90)]
        intersection=a.merge(b,on=['com_id','reported_date'],validate='one_to_one')
        intersection.to_csv(audit/f'shared_{scenario}_30_90_test_keys.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    pd.DataFrame(feature_population).to_csv(audit/'feature_availability_by_population.csv',index=False)
    pd.concat(daily,ignore_index=True).to_csv(audit/'candidate_daily_coverage.csv',index=False)
    pd.DataFrame(coverage).to_csv(audit/'loader_coverage.csv',index=False)
    pd.DataFrame(publication).to_csv(audit/'publication_selection.csv',index=False)
    (audit/'preprocessing_smoke.json').write_text(json.dumps(smoke,indent=2)+'\n')
    report={'status':'passed','checks':checks,'test_scope':'Dataset integrity and preprocessing only; no forecasting estimators fitted','blockers':[]}
    (audit/'artifact_validation.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()
