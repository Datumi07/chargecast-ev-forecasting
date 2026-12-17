"""Rebuild V2.1 without overwriting V1/V2 artifacts or training models."""
import argparse
from dataclasses import asdict,replace
import gzip
import io
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from src.asof_history import Policy,session_events,source_ready,evidence,asof_history,lifecycle_context,frame_features,KEY
from src.lifecycle_data import ingest,save_csv,profiles
from src.auxiliary_data import ingest_auxiliary,causal_features

ROOT=Path(__file__).resolve().parents[1]


def verify_raw(raw,audit):
    inputs=pd.concat([pd.read_csv(audit/'ingestion_audit.csv'),pd.read_csv(audit/'auxiliary_ingestion_audit.csv')],ignore_index=True)
    if len(inputs)!=52:raise ValueError('Expected complete four-source manifest')
    records=[]
    for row in inputs.itertuples():
        value=hashlib.sha256((raw/row.file).read_bytes()).hexdigest()
        if value!=row.sha256:raise ValueError('Raw fingerprint changed: '+row.file)
        records.append({'file':row.file,'sha256':value,'verified':True})
    return records



def availability_table(audit,policy):
    rows=pd.concat([pd.read_csv(audit/'ingestion_audit.csv'),pd.read_csv(audit/'auxiliary_ingestion_audit.csv')],ignore_index=True)
    rows['assumed_source_usable_date']=source_ready(rows.month,policy)
    rows['publication_timestamp_verified']=False
    rows['daily_matching_events_simulated']=rows.kind.eq('sessions')
    save_csv(rows[['file','kind','month','assumed_source_usable_date','publication_timestamp_verified','daily_matching_events_simulated','sha256']],audit/'source_availability.csv')

def normalize(raw,out,audit,delay=1):
    s,r,months=ingest(raw,audit)
    t,n=ingest_auxiliary(raw,audit,s,r,delay)
    for frame,name in [(s,'sessions_normalized_v21.csv.gz'),(r,'registry_monthly_v21.csv'),(t,'tickets_normalized_v21.csv.gz'),(n,'network_summary_v21.csv')]:save_csv(frame,out/name)



def configure_ticket_availability(t,policy):
    t=t.copy()
    source_stamp=pd.Series(source_ready(t.report_month,policy)-pd.Timedelta(days=1),index=t.index)
    t['available_date']=pd.concat([source_stamp,t.date_reported.dt.normalize()],axis=1).max(axis=1)
    t['closure_available_date']=pd.concat([t.available_date,t.date_closed.dt.normalize()],axis=1).max(axis=1).where(t.date_closed.notna() & ~t.closure_invalid & ~t.closure_parse_failed)
    return t

def recover_copies(s,audit):
    parts=[]
    for chunk in pd.read_csv(audit/'excluded_records.csv',chunksize=200000,low_memory=False,dtype={'com_id':'string','report_month':'string'}):
        copies=chunk[chunk.exclusion_reason.eq('duplicate_copy_v1_rule')]
        if len(copies):parts.append(copies.drop(columns='exclusion_reason'))
    if parts:
        d=pd.concat(parts,ignore_index=True)
        d['start_time']=pd.to_datetime(d.start_time)
        d['reported_date']=d.start_time.dt.normalize()
        s=pd.concat([s,d],ignore_index=True)
    return s


def registry_audit(r,n,policy):
    results=[]
    for month,g in r.groupby('report_month'):
        summary=n.loc[n.report_month.eq(month),'unit_count'].sum()
        duplicate=g.com_id.duplicated().sum()
        scale=pd.to_numeric(g.reliability_pct,errors='coerce')
        # Registry rows are population reports independently published from
        # session logs. Small excesses are retained and explained, not dropped.
        acceptable=not duplicate and g.com_id.notna().all() and scale.notna().all() and scale.between(0,100).all() and 0<=len(g)-summary<=2
        results.append({'report_month':month,'registry_rows':len(g),'unique_devices':g.com_id.nunique(),'network_summary_units':summary,'excess_registry_rows':len(g)-summary,'duplicate_ids':duplicate,'valid_uptime_scale':bool(scale.between(0,100).all()),'registry_presence_reliable_assumption':bool(acceptable and policy.registry_reliable),'session_gap_month':any(pd.Period(a,'M')<=pd.Period(month,'M')<=pd.Period(b,'M') for a,b,_ in policy.network_gaps)})
    return pd.DataFrame(results)


def target_policies(p,s,r,t,policy):
    """Keep retrospective baseline; separate initial evidence needed for labels."""
    result=p.drop(columns=['sessions_at_source_release'],errors='ignore').copy()
    em=session_events(s,'monthly_report',policy)
    eg={k:g for k,g in em.groupby('com_id')};rg={k:g for k,g in r.groupby('com_id')};tg={k:g for k,g in t.groupby('com_id')}
    ready_values=np.full(len(result),np.datetime64('NaT'),dtype='datetime64[ns]')
    for device,g in result.groupby('com_id',sort=False):
        e=eg.get(device,em.iloc[:0]);rr=rg.get(device,r.iloc[:0]);tt=tg.get(device,t.iloc[:0])
        ev=evidence(e,rr,tt,policy);days=g.reported_date.to_numpy()
        birth=np.full(len(g),np.datetime64('NaT'),dtype='datetime64[ns]')
        if len(ev):
            qualifies=pd.to_datetime(ev.evidence_date).to_numpy()[None,:]<=days[:,None]
            birth=np.where(qualifies,pd.to_datetime(ev.ready).to_numpy()[None,:],np.datetime64('2260-01-01')).min(axis=1)
        base=source_ready(g.report_month,policy).to_numpy()
        latest=e.groupby('reported_date').event_ready.max()
        contributing=g.reported_date.map(latest).to_numpy(dtype='datetime64[ns]')
        final=np.maximum(base,birth)
        final=np.where(np.isnat(contributing),final,np.maximum(final,contributing))
        # This is a training-label availability control, NOT a feature mask.
        ready_values[g.index]=np.where(g.target_valid,final,np.datetime64('NaT'))
    result['label_ready_at']=ready_values
    monthly=t.loc[t.usable_event & t.ticket_type.eq('fault')].groupby(['com_id','report_month']).agg(communication=('is_communication_fault','max'),fault_count=('ticket_id','size'))
    result=result.join(monthly,on=['com_id','report_month'])
    uptime=r[['com_id','report_month','reliability_pct']]
    result=result.merge(uptime,on=['com_id','report_month'],how='left',validate='many_to_one')
    result['registry_present']=result.reliability_pct.notna()
    risk=result.observation_period.eq('after_last_observation')|result.communication.eq(True)|(result.reliability_pct.lt(90)&result.fault_count.gt(0))|(~result.registry_present & result.month_session_rows.le(2))
    result['conservative_zero_withheld']=result.is_inferred_zero & risk
    result['target_conservative']=result.sessions_target.mask(result.conservative_zero_withheld).astype('Int64')
    return result.drop(columns=['communication','fault_count','reliability_pct'])


def zero_audit(p,r,t,audit):
    q=p[['com_id','reported_date','report_month','sessions_target','target_valid','is_inferred_zero','target_conservative','conservative_zero_withheld','coverage_status','observation_period','month_session_rows','registry_present']].copy()
    q=q.merge(r[['com_id','report_month','reliability_pct']],on=['com_id','report_month'],how='left',validate='many_to_one')
    fault=t.loc[t.usable_event & t.ticket_type.eq('fault')].groupby(['com_id','report_month']).agg(communication_fault=('is_communication_fault','max'),other_fault_count=('is_communication_fault',lambda v:int((~v).sum())))
    q=q.join(fault,on=['com_id','report_month'])
    q['monthly_frequency_band']=pd.cut(q.month_session_rows.fillna(0),[-1,0,2,10,30,np.inf],labels=['0','1-2','3-10','11-30','31+']).astype('string')
    q['uptime_band']=pd.cut(q.reliability_pct,[-.1,50,90,99,100],include_lowest=True).astype('string').fillna('unknown')
    q['communication_fault']=q.communication_fault.eq(True)
    q['other_fault']=q.other_fault_count.fillna(0).gt(0)
    for factor in ['monthly_frequency_band','registry_present','uptime_band','communication_fault','other_fault','coverage_status','observation_period']:
        q.groupby(factor,dropna=False).agg(device_days=('com_id','size'),valid_baseline=('target_valid','sum'),inferred_zeros=('is_inferred_zero','sum'),zeros_withheld=('conservative_zero_withheld','sum'),conservative_valid=('target_conservative','count')).to_csv(audit/f'zero_sensitivity_{factor}.csv')
    boundary=q.loc[q.target_valid & q.observation_period.eq('after_last_observation')]
    save_csv(boundary,audit/'after_last_observation_valid_rows.csv.gz')
    all13=set(r.groupby('com_id').report_month.nunique().loc[lambda a:a.eq(13)].index)
    low=q.loc[q.com_id.isin(all13)].groupby('com_id').agg(total_sessions=('sessions_target','sum'),valid_days=('target_valid','sum'),zero_days=('is_inferred_zero','sum'),zeros_withheld=('conservative_zero_withheld','sum'))
    low['total_sessions']=low.total_sessions.where(low.valid_days.gt(0))
    low['mean_valid_sessions']=low.total_sessions/low.valid_days.replace(0,np.nan)
    low.sort_values('total_sessions').to_csv(audit/'all_13_month_low_utilization.csv')
    return {'baseline_valid_targets':int(q.target_valid.sum()),'conservative_valid_targets':int(q.target_conservative.notna().sum()),'zero_targets_withheld':int(q.conservative_zero_withheld.sum()),'after_last_observation_valid_rows':len(boundary),'after_last_observation_positive_rows':int(boundary.sessions_target.gt(0).sum()),'shared_valid_evaluation_rows':int((q.target_conservative.notna() & q.reported_date.ge('2026-02-01')).sum())}


def write_batches(buffers,handles,headers):
    for key,frames in buffers.items():
        if frames:
            pd.concat(frames,ignore_index=True).to_csv(handles[key],index=False,header=not headers[key],lineterminator='\n')
            headers[key]=True;frames.clear()


def generate(s,r,t,p,months,policy,out,audit):
    events={scenario:session_events(s,scenario,policy) for scenario in ['daily_feed','monthly_report']}
    groups={sc:{k:g for k,g in e.groupby('com_id')} for sc,e in events.items()}
    rg={k:g for k,g in r.groupby('com_id')};tg={k:g for k,g in t.groupby('com_id')}
    auxiliary,auxcols=causal_features(p,t,r,policy.publication_delay_days)
    save_csv(auxiliary,out/'auxiliary_features_v21.csv.gz')
    for sc in events:(out/sc).mkdir(parents=True,exist_ok=True)
    keys=[(sc,w) for sc in events for w in (30,90)]
    handles={key:io.TextIOWrapper(gzip.GzipFile(filename=str(out/key[0]/f'features_{key[1]}d.csv.gz'),mode='wb',compresslevel=3,mtime=0),encoding='utf-8',newline='') for key in keys}
    lifecycle_handles={sc:io.TextIOWrapper(gzip.GzipFile(filename=str(out/f'dynamic_lifecycle_{sc}.csv.gz'),mode='wb',compresslevel=3,mtime=0),encoding='utf-8',newline='') for sc in events}
    headers={key:False for key in keys};buffers={key:[] for key in keys};manifests={};coverage=[];feature_availability={};early=[];samples=[];final=[]
    for number,(device,g) in enumerate(p.groupby('com_id',sort=False),1):
        rr=rg.get(device,r.iloc[:0]);tt=tg.get(device,t.iloc[:0]);em=groups['monthly_report'].get(device,events['monthly_report'].iloc[:0])
        for sc in events:
            e=groups[sc].get(device,events[sc].iloc[:0])
            cache=asof_history(g.reported_date,e,rr,tt,months,sc,policy)
            context=lifecycle_context(g.reported_date,em,rr,tt,months,policy,e)
            dynamic=g[KEY].reset_index(drop=True).join(context)
            dynamic['device_known_asof']=cache[2]
            dynamic.to_csv(lifecycle_handles[sc],index=False,header=number==1,lineterminator='\n')
            for w in (30,90):
                f,cols=frame_features(g,e,rr,tt,months,sc,w,policy,em,cache,context)
                aux=auxiliary.loc[g.index].reset_index(drop=True)
                f=pd.concat([f,aux[auxcols]],axis=1)
                cols += [c for c in auxcols if w==90 or not c.endswith('90d')]
                f['complete_features']=f[cols].notna().all(axis=1)
                manifests[(sc,w)]={'version':'2.1','scenario':sc,'session_history_days':w,'predictors':cols,'fixed_context':[c for c in context if c not in ['device_status','device_status_reason']],'missing_policy':{'numeric_strategy':'median','entirely_missing':'constant_zero','add_indicators':True},'label_availability':'label_ready_at <= fit_origin; retrospective targets are not daily-feed confirmations','source_publication_delay_days':policy.publication_delay_days}
                buffers[(sc,w)].append(f)
                for split,chunk in f[f.recommended_period].groupby('split'):
                    coverage.append({'scenario':sc,'window':w,'split':split,'devices':1,'rows':len(chunk),'known_devices':int(chunk.device_known_asof.any()),'eligible_devices':int(chunk.forecast_eligible.any()),'evaluated_devices':int(chunk.evaluation_eligible.any()),'candidates':int(chunk.forecast_candidate.sum()),'forecast_eligible':int(chunk.forecast_eligible.sum()),'fallback_rows':int(chunk.requires_fallback.sum()),'valid_retrospective_labels':int(chunk.target_valid.sum()),'evaluation_eligible':int(chunk.evaluation_eligible.sum()),'no_session_history':int(chunk[f'valid_days_{w}'].eq(0).sum()),'complete_features':int(chunk.complete_features.sum())})
                    availability=chunk.loc[chunk.forecast_candidate]
                    nonmissing=availability[cols].notna().sum()
                    for col in cols:
                        key=(sc,w,split,col)
                        totals=feature_availability.setdefault(key,[0,0])
                        totals[0]+=len(availability);totals[1]+=int(nonmissing[col])
                for day in ['2026-02-01','2026-03-01','2026-07-01','2026-09-01']:
                    pos=np.flatnonzero(g.reported_date.eq(day))
                    if len(pos):
                        i=pos[0];lo=max(0,i-w);dates=g.reported_date.to_numpy()[lo:i]
                        count=int(np.sum(np.isfinite(cache[0][i,lo:i]) & (dates<np.datetime64('2026-02-01'))))
                        early.append({'scenario':sc,'window':w,'origin':day,'early_valid_days':count,'devices_with_early_history':int(count>0)})
            if number%200==1:
                for day in ['2026-06-03','2026-07-01','2026-09-01']:
                    pos=np.flatnonzero(g.reported_date.eq(day))
                    if len(pos):
                        i=pos[0];lo=max(0,i-90)
                        for j in range(lo,i):samples.append({'com_id':device,'scenario':sc,'cutoff':day,'historical_date':g.reported_date.iloc[j],'history_value':cache[0][i,j],'history_valid_asof':bool(cache[1][i,j]),'is_inferred_zero_asof':bool(cache[1][i,j] and cache[0][i,j]==0),'first_observation_asof':cache[3][i]})
        final_context=lifecycle_context(pd.DatetimeIndex([pd.Timestamp(months[-1]+'-01')+pd.offsets.MonthEnd(0)+pd.Timedelta(days=policy.publication_delay_days+1)]),em,rr,tt,months,policy,em)
        final_context['com_id']=device;final.append(final_context)
        if number%128==0:
            write_batches(buffers,handles,headers)
            print('Exported',number,'devices',flush=True)
    write_batches(buffers,handles,headers)
    for handle in list(handles.values())+list(lifecycle_handles.values()):handle.close()
    for (sc,w),manifest in manifests.items():(out/sc/f'predictors_{w}d.json').write_text(json.dumps(manifest,indent=2)+'\n')
    stats=pd.DataFrame(coverage).groupby(['scenario','window','split']).sum().reset_index();save_csv(stats,audit/'scenario_coverage.csv')
    availability=pd.DataFrame([{'scenario':key[0],'window':key[1],'split':key[2],'feature':key[3],'candidate_rows':counts[0],'nonmissing_rows':counts[1]} for key,counts in feature_availability.items()])
    availability['availability_ratio']=availability.nonmissing_rows/availability.candidate_rows.replace(0,np.nan)
    save_csv(availability,audit/'feature_availability.csv')
    save_csv(pd.DataFrame(early).groupby(['scenario','window','origin']).sum().reset_index(),audit/'early_history_influence.csv')
    save_csv(pd.DataFrame(samples),audit/'asof_history_samples.csv.gz')
    final=pd.concat(final,ignore_index=True)
    profile=profiles(p)
    profile=profile.merge(final,on='com_id',validate='one_to_one')
    save_csv(profile,out/'device_profiles_v21.csv')
    canonicalize_exports(out)
    return stats,final




def canonicalize_exports(out):
    for path in Path(out).rglob('*.gz'):
        with path.open('r+b') as stream:
            header=stream.read(10)
            if header[:2]!=b'\x1f\x8b' or header[3]&2:raise ValueError('Unexpected gzip header')
            stream.seek(4);stream.write(b'\0'*4)

def enrich_profiles(out):
    """Final EDA metadata only; never joined to historical predictor frames."""
    s=pd.read_csv(out/'sessions_normalized_v21.csv.gz',usecols=['com_id','report_month','reported_date'],dtype={'com_id':'string'},parse_dates=['reported_date'])
    r=pd.read_csv(out/'registry_monthly_v21.csv',usecols=['com_id','report_month'],dtype={'com_id':'string'})
    t=pd.read_csv(out/'tickets_normalized_v21.csv.gz',usecols=['com_id','report_month','date_reported'],dtype={'com_id':'string'},parse_dates=['date_reported'])
    t=t.loc[t.com_id.notna() & t.date_reported.notna()]
    start=r.assign(evidence_date=pd.to_datetime(r.report_month+'-01'))[['com_id','evidence_date']]
    end=r.assign(evidence_date=pd.to_datetime(r.report_month+'-01')+pd.offsets.MonthEnd(0))[['com_id','evidence_date']]
    dates=s[['com_id','reported_date']].rename(columns={'reported_date':'evidence_date'})
    ticket_dates=t.assign(evidence_date=t.date_reported.dt.normalize())[['com_id','evidence_date']]
    first=pd.concat([start,dates,ticket_dates]).groupby('com_id').evidence_date.min().rename('first_observation_date')
    last=pd.concat([end,dates,ticket_dates]).groupby('com_id').evidence_date.max().rename('last_observation_date')
    presence=pd.concat([r.assign(registry=True),s[['com_id','report_month']].drop_duplicates().assign(session=True),t[['com_id','report_month']].drop_duplicates().assign(ticket=True)]).groupby(['com_id','report_month']).any().reset_index()
    save_csv(presence,out/'presence_monthly_v21.csv')
    history=presence.groupby('com_id').report_month.agg(';'.join).rename('monthly_presence_history')
    profile=pd.read_csv(out/'device_profiles_v21.csv',dtype={'com_id':'string'})
    cols=['first_observation_date','last_observation_date','monthly_presence_history','conservative_valid_days','conservative_zeros_withheld']
    profile=profile.drop(columns=cols,errors='ignore').join(first,on='com_id').join(last,on='com_id').join(history,on='com_id')
    panel=pd.read_csv(out/'daily_panel_v21.csv.gz',usecols=['com_id','target_conservative','conservative_zero_withheld'],dtype={'com_id':'string'})
    totals=panel.groupby('com_id').agg(conservative_valid_days=('target_conservative','count'),conservative_zeros_withheld=('conservative_zero_withheld','sum'))
    save_csv(profile.join(totals,on='com_id'),out/'device_profiles_v21.csv')

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--raw',type=Path,default=ROOT/'data/raw')
    ap.add_argument('--config',type=Path,default=ROOT/'config/lifecycle_v2_1.json')
    ap.add_argument('--output',type=Path,default=ROOT/'data/processed/lifecycle_v2_1')
    ap.add_argument('--from-raw',action='store_true')
    args=ap.parse_args();policy=Policy(**json.loads(args.config.read_text()))
    out=args.output;audit=ROOT/'reports'/out.name;
    if (out/'FREEZE.json').exists():raise ValueError('Frozen dataset: choose a new --output to rebuild')
    out.mkdir(parents=True,exist_ok=True);audit.mkdir(parents=True,exist_ok=True)
    preservation=audit/'baseline_preservation.json'
    if not preservation.exists():
        from src.package_v2_audit import digest
        base=[ROOT/'data/processed/daily_panel.csv.gz',ROOT/'data/processed/registry_monthly.csv']
        for directory in ['data/processed/lifecycle_v2','reports/lifecycle_v2']:
            base.extend(path for path in (ROOT/directory).rglob('*') if path.is_file())
        preservation.write_text(json.dumps({path.relative_to(ROOT).as_posix():digest(path) for path in base},indent=2)+'\n')
    if args.from_raw:normalize(args.raw,out,audit,policy.publication_delay_days)
    raw_records=verify_raw(args.raw,audit)
    availability_table(audit,policy)
    s=pd.read_csv(out/'sessions_normalized_v21.csv.gz',dtype={'com_id':'string','report_month':'string'},parse_dates=['start_time','reported_date'],low_memory=False)
    r=pd.read_csv(out/'registry_monthly_v21.csv',dtype={'com_id':'string','report_month':'string'},low_memory=False)
    r['local_authority']=r.local_authority.fillna(r.get('local_authority_area'))
    t=pd.read_csv(out/'tickets_normalized_v21.csv.gz',dtype={'com_id':'string','ticket_id':'string','report_month':'string'},parse_dates=['date_reported','date_closed','available_date','closure_available_date'],low_memory=False)
    t=configure_ticket_availability(t,policy)
    n=pd.read_csv(out/'network_summary_v21.csv',dtype={'report_month':'string'})
    save_csv(r,out/'registry_monthly_v21.csv')
    reliability=registry_audit(r,n,policy);save_csv(reliability,audit/'registry_reliability.csv')
    supported=reliability.loc[reliability.registry_presence_reliable_assumption,'report_month'].tolist()
    chosen=sorted(set(supported)&set(policy.reliable_registry_months)) if policy.reliable_registry_months else sorted(supported)
    policy=replace(policy,reliable_registry_months=tuple(chosen),registry_reliable=policy.registry_reliable and bool(chosen))
    s=recover_copies(s,audit)
    p=pd.read_csv(ROOT/'data/processed/lifecycle_v2/daily_panel_v2.csv.gz',dtype={'com_id':'string','sessions_target':'Int64'},parse_dates=['reported_date','label_available_date'])
    months=sorted(r.report_month.unique())
    dedup=session_events(s,'monthly_report',policy)
    counts=dedup.groupby(KEY).size().rename('actual')
    observed=p[KEY+['observed_session_rows']].join(counts,on=KEY)
    if not observed.observed_session_rows.eq(observed.actual.fillna(0)).all():raise ValueError('Regenerated raw counts disagree with frozen V2 baseline')
    print('Raw hashes and regenerated session counts verified; building label controls',flush=True)
    p=target_policies(p,s,r,t,policy)
    zero=zero_audit(p,r,t,audit)
    save_csv(p,out/'daily_panel_v21.csv.gz')
    print('Generating four scenario/lookback exports',flush=True)
    stats,final=generate(s,r,t,p,months,policy,out,audit)
    enrich_profiles(out)
    # Common panel lifecycle is published-month context; scenario candidate masks
    # are kept in the separate scenario exports rather than conflated.
    context=pd.read_csv(out/'dynamic_lifecycle_monthly_report.csv.gz',dtype={'com_id':'string'},parse_dates=['reported_date'])
    p=p.drop(columns=['device_status','device_status_reason'],errors='ignore').merge(context[KEY+['device_status','device_status_reason']],on=KEY,validate='one_to_one')
    save_csv(p,out/'daily_panel_v21.csv.gz')
    result={'version':'2.1','devices':int(p.com_id.nunique()),'device_days':len(p),'valid_targets':int(p.target_valid.sum()),'positive_targets':int(p.sessions_target.gt(0).sum()),'inferred_zeros':int(p.is_inferred_zero.sum()),'missing_targets':int(p.sessions_target.isna().sum()),'calendar_eligible_labels':int((p.target_valid&p.recommended_period).sum()),'calendar_eligible_devices':int(p.loc[p.target_valid&p.recommended_period,'com_id'].nunique()),'calendar_labels_by_split':p.loc[p.target_valid&p.recommended_period].groupby('split').size().to_dict(),'final_lifecycle':final.device_status.value_counts().to_dict(),'zero_policy':zero,'raw_fingerprints':raw_records,'policy':asdict(policy),'status':'PENDING_VALIDATION'}
    (audit/'reconstruction.json').write_text(json.dumps(result,indent=2,default=str)+'\n')
    (out/'effective_policy.json').write_text(json.dumps(asdict(policy),indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ['raw_fingerprints','policy']},indent=2),flush=True)


if __name__=='__main__':main()
