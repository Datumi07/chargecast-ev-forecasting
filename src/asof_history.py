"""V2.1 as-of session history. Never reads retrospective target validity."""
from dataclasses import dataclass, asdict
import numpy as np
import pandas as pd

KEY=['com_id','reported_date']
SESSION_KEYS=['com_id','start_time','site_name','charging_type','connector_id','currency','energy_kwh','amount','duration_raw']

@dataclass(frozen=True)
class Policy:
    publication_delay_days:int=1
    daily_zero_carry_days:int=7
    min_valid_days:int=2
    history_min_valid_days:int=2
    early_history_start:str|None=None
    reliable_registry_months:tuple=()
    registry_reliable:bool=True
    inactive_months:int=3
    active_months:int=9
    active_window:int=13
    recent_required:int=2
    new_months:int=6
    new_ratio:float=.8
    network_gaps:tuple=(('2026-08-01','2026-08-02','2026-08-03'),)
    uncertain_dates:tuple=('2025-10-26','2026-03-29')

    def __post_init__(self):
        if self.publication_delay_days<0 or self.daily_zero_carry_days<0 or self.min_valid_days<1 or self.history_min_valid_days<1:
            raise ValueError('Invalid availability/coverage threshold')
        if not 0<=self.new_ratio<=1 or min(self.inactive_months,self.active_months,self.active_window,self.recent_required,self.new_months)<1:
            raise ValueError('Invalid lifecycle threshold')


def source_ready(months,policy):
    return pd.DatetimeIndex(pd.to_datetime(months.astype(str)+'-01')+pd.offsets.MonthEnd(0)+pd.Timedelta(days=policy.publication_delay_days+1))


def session_events(s,scenario,policy):
    if scenario not in ('daily_feed','monthly_report'):raise ValueError('Unknown scenario')
    e=s.copy()
    e['reported_date']=pd.to_datetime(e.reported_date)
    e['source_ready']=source_ready(e.report_month,policy)
    e['matching_source']=e.reported_date.dt.strftime('%Y-%m').eq(e.report_month)
    ready=e.source_ready.copy()
    if scenario=='daily_feed':ready=ready.where(~e.matching_source,e.reported_date+pd.Timedelta(days=1))
    e['event_ready']=pd.concat([ready,e.reported_date+pd.Timedelta(days=1)],axis=1).max(axis=1)
    # Same identity rule as V1, but choose the FIRST AVAILABLE copy, not a
    # full-dataset workbook-order winner. Future copies cannot remove evidence.
    keys=[c for c in SESSION_KEYS if c in e]
    if not {'com_id','start_time'}<=set(keys):keys=['com_id','reported_date']+(['event_id'] if 'event_id' in e else [])
    return e.sort_values(['event_ready','source_ready'],kind='stable').drop_duplicates(keys,keep='first')


def ticket_evidence(t,policy):
    if t is None or t.empty:return pd.DataFrame(columns=['com_id','evidence_date','ready'])
    q=t.loc[t.com_id.notna() & t.date_reported.notna()].copy()
    q['evidence_date']=pd.to_datetime(q.date_reported).dt.normalize()
    q['ready']=np.maximum(source_ready(q.report_month,policy).to_numpy(),(q.evidence_date+pd.Timedelta(days=1)).to_numpy())
    return q[['com_id','evidence_date','ready']]


def evidence(e,r,t,policy):
    a=e[['com_id','reported_date','event_ready']].rename(columns={'reported_date':'evidence_date','event_ready':'ready'})
    b=r[['com_id','report_month']].copy()
    b['evidence_date']=pd.to_datetime(b.report_month.astype(str)+'-01')
    b['ready']=source_ready(b.report_month,policy)
    parts=[part for part in [a,b[['com_id','evidence_date','ready']],ticket_evidence(t,policy)] if len(part)]
    return pd.concat(parts,ignore_index=True) if parts else pd.DataFrame({'com_id':pd.Series(dtype='string'),'evidence_date':pd.Series(dtype='datetime64[ns]'),'ready':pd.Series(dtype='datetime64[ns]')})


def history_matrix(dates,e,r,t,months,policy):
    """Rows=cutoff dates, columns=calendar history dates; strictly as-of evidence."""
    dates=pd.DatetimeIndex(dates);n=len(dates)
    d=dates.to_numpy()
    counts=np.zeros((n,n),dtype=np.int32)
    if len(e):
        lo=np.searchsorted(d,e.event_ready.to_numpy(),side='left')
        hi=np.searchsorted(d,e.reported_date.to_numpy(),side='left')
        ok=(lo<n)&(hi<n)&(hi>=0)
        ok &= np.where(hi<n,d[np.minimum(hi,n-1)]==e.reported_date.to_numpy(),False)
        np.add.at(counts,(lo[ok],hi[ok]),1)
    counts=counts.cumsum(axis=0)
    ev=evidence(e,r,t,policy)
    first=np.full(n,np.datetime64('NaT'),dtype='datetime64[ns]')
    known=np.zeros(n,dtype=bool)
    if len(ev):
        ed=pd.to_datetime(ev.evidence_date).to_numpy();ready=pd.to_datetime(ev.ready).to_numpy()
        observed=ready[None,:]<=d[:,None]
        known=observed.any(axis=1)
        lower=np.where(observed,ed[None,:],np.datetime64('2260-01-01')).min(axis=1)
        first=np.where(known,lower,np.datetime64('NaT'))
    boundary=dates.is_month_start|dates.is_month_end|dates.isin(pd.to_datetime(policy.uncertain_dates))
    blocked=np.broadcast_to(boundary,(n,n)).copy()
    for start,end,known_at in policy.network_gaps:
        blocked |= (d[:,None]>=np.datetime64(known_at)) & ((d[None,:]>=np.datetime64(start))&(d[None,:]<=np.datetime64(end)))
    historical=d[None,:]<d[:,None]
    within=(d[None,:]>=first[:,None]) & known[:,None]
    month_str=dates.strftime('%Y-%m').to_numpy()
    first_session=e.groupby('report_month').reported_date.min() if len(e) else pd.Series(dtype='datetime64[ns]')
    report_ready={m:max(source_ready(pd.Series([m]),policy)[0],first_session.loc[m]+pd.Timedelta(days=1)) for m in first_session.index}
    ready_per_day=pd.to_datetime(pd.Series(month_str).map(report_ready)).fillna(pd.Timestamp('2260-01-01')).to_numpy()
    month_activity=d[:,None]>=ready_per_day[None,:]
    monthly_valid=historical & within & month_activity & ~blocked
    return counts,monthly_valid,blocked,historical,known,first


def asof_history(dates,e,r,t,months,scenario,policy):
    counts,valid,blocked,historical,known,first=history_matrix(dates,e,r,t,months,policy)
    dates=pd.DatetimeIndex(dates);d=dates.to_numpy();n=len(dates)
    if scenario=='daily_feed':
        # Simulated collection remains monitored for N days AFTER a positive
        # matching-day event. No registry/ticket or future event starts monitoring.
        anchors=np.zeros(n,dtype=bool)
        q=e[e.matching_source]
        if len(q): anchors=dates.isin(q.reported_date)
        last=np.maximum.accumulate(np.where(anchors,np.arange(n),-100000))
        monitored=(np.arange(n)-last<=policy.daily_zero_carry_days)&(last>=0)
        daily=(counts>0)|monitored[None,:]
        valid |= historical & daily & ~blocked
    if policy.early_history_start:
        valid &= d[None,:]>=np.datetime64(policy.early_history_start)
    values=np.where(valid,counts,np.nan)
    return values,valid,known,first


def lifecycle_context(dates,e_monthly,r,t,months,policy,e_scenario=None):
    """Completed published monthly context; ticket-only knowledge is not ACTIVE."""
    dates=pd.DatetimeIndex(dates);d=dates.to_numpy();n=len(dates)
    out=pd.DataFrame(index=np.arange(n))
    reg=set(r.report_month)
    session=set(e_monthly.report_month)
    operational=reg|session
    ready=source_ready(pd.Series(months),policy).to_numpy()
    completed=ready[None,:]<=d[:,None]
    regbits=np.array([m in reg for m in months])
    sesbits=np.array([m in session for m in months])
    registry_present=completed & regbits[None,:]
    earliest=e_monthly.groupby('report_month').event_ready.min() if len(e_monthly) else pd.Series(dtype='datetime64[ns]')
    earliest_per_month=pd.to_datetime(pd.Series(months).map(earliest)).fillna(pd.Timestamp('2260-01-01')).to_numpy()
    session_present=completed & (d[:,None]>=earliest_per_month[None,:])
    present=registry_present | session_present
    out['months_present']=registry_present.sum(axis=1)
    out['months_with_sessions']=session_present.sum(axis=1)
    tickets=ticket_evidence(t,policy)
    ticket_known=np.any(pd.to_datetime(tickets.ready).to_numpy()[None,:]<=d[:,None],axis=1) if len(tickets) else np.zeros(n,dtype=bool)
    counts=present.sum(axis=1)
    age=np.zeros(n,dtype=int);recent=np.zeros(n,dtype=int);missing=np.zeros(n,dtype=int)
    ratio=np.full(n,np.nan);labels=[];reasons=[]
    reliable=set(policy.reliable_registry_months) if policy.reliable_registry_months else set(months)
    signatures=np.concatenate([completed,present,registry_present],axis=1)
    _, representatives, inverse=np.unique(signatures,axis=0,return_index=True,return_inverse=True)
    cached={}
    for i in representatives:
        available=np.flatnonzero(completed[i]);seen=np.flatnonzero(present[i])
        status,reason='UNKNOWN','insufficient_or_ambiguous_published_evidence'
        if len(seen):
            age[i]=int((available>=seen[0]).sum());ratio[i]=len(seen)/age[i]
            tail=available[-3:];recent[i]=int(present[i,tail].sum())
            for j in reversed(available):
                if present[i,j]:break
                missing[i]+=1
            inactive_tail=available[-policy.inactive_months:]
            reliable_absence=policy.registry_reliable and registry_present[i].any() and len(inactive_tail)==policy.inactive_months and all(months[j] in reliable for j in inactive_tail)
            if reliable_absence and not present[i,inactive_tail].any():status,reason='INACTIVE','absent_from_reliable_published_registry_and_sessions_presumed'
            elif seen[0]!=0 and age[i]<=policy.new_months and ratio[i]>=policy.new_ratio and recent[i]>0:status,reason='NEW','recent_consistent_published_observation_not_installation'
            elif present[i,available[-policy.active_window:]].sum()>=policy.active_months and recent[i]>=policy.recent_required:status,reason='ACTIVE','established_recent_published_operational_presence'
        elif ticket_known[i]:reason='ticket_only_no_operational_presence_proof'
        cached[i]=(age[i],ratio[i],recent[i],missing[i],status,reason)
    for i in range(n):
        source=representatives[inverse[i]]
        age[i],ratio[i],recent[i],missing[i],status,reason=cached[source]
        if not present[i].any() and ticket_known[i]:reason='ticket_only_no_operational_presence_proof'
        labels.append(status);reasons.append(reason)
    out['months_since_first_observation']=age
    out['historical_presence_ratio']=ratio
    out['recent_presence_count']=recent
    out['consecutive_missing_months']=missing
    out['device_status']=labels;out['device_status_reason']=reasons
    for label in ['ACTIVE','NEW','INACTIVE','UNKNOWN']:out['status_'+label.lower()]=out.device_status.eq(label).astype(int)
    e=e_monthly if e_scenario is None else e_scenario
    last=np.full(n,np.nan)
    if len(e):
        eligible=(e.event_ready.to_numpy()[None,:]<=d[:,None])&(e.reported_date.to_numpy()[None,:]<d[:,None])
        age_days=(d[:,None]-e.reported_date.to_numpy()[None,:])/np.timedelta64(1,'D')
        vals=np.where(eligible,age_days,np.inf).min(axis=1)
        last=np.where(np.isfinite(vals),vals,np.nan)
    out['days_since_last_available_session']=last
    return out


def frame_features(g,e,r,t,months,scenario,window,policy,e_monthly=None,history_cache=None,context_cache=None):
    """Generate predictors without accessing any retrospective target mask."""
    if window not in (30,90):raise ValueError('window must be 30 or 90')
    dates=pd.DatetimeIndex(g.reported_date);n=len(g)
    values,valid,known,first=history_cache if history_cache is not None else asof_history(dates,e,r,t,months,scenario,policy)
    f=g[[c for c in KEY+['sessions_target','target_valid','recommended_period','split','label_available_date','label_ready_at','target_conservative'] if c in g]].reset_index(drop=True).copy()
    additions={'scenario':scenario,'session_history_days':window,'prediction_cutoff':dates,'weekday':dates.weekday,'month':dates.month}
    predictors=['weekday','month']
    for lag in (1,7,14,28):
        j=np.arange(n)-lag;ok=j>=0
        vals=np.full(n,np.nan);vals[ok]=values[np.arange(n)[ok],j[ok]]
        additions[f'lag_{lag}']=vals;additions[f'lag_{lag}_missing']=np.isnan(vals).astype(int)
        predictors += [f'lag_{lag}',f'lag_{lag}_missing']
    for w in sorted({7,30,window}):
        positions=np.arange(n)[:,None]-np.arange(1,w+1)[None,:]
        a=values[np.arange(n)[:,None],np.maximum(positions,0)]
        a=np.where(positions>=0,a,np.nan)
        ok=np.isfinite(a);count=ok.sum(axis=1);total=np.where(ok,a,0).sum(axis=1)
        mean=np.divide(total,count,out=np.full(n,np.nan),where=count>0)
        squares=np.where(ok,(a-mean[:,None])**2,0).sum(axis=1)
        stats={'valid_days':count,'coverage_ratio':count/w,'missing_days':w-count,
               'mean_sessions':np.where(count>=policy.min_valid_days,mean,np.nan),
               'demand_std':np.sqrt(np.divide(squares,count-1,out=np.full(n,np.nan),where=count>=max(2,policy.min_valid_days))),
               'zero_day_ratio':np.divide((ok&(a==0)).sum(axis=1),count,out=np.full(n,np.nan),where=count>0),
               'positive_day_ratio':np.divide((ok&(a>0)).sum(axis=1),count,out=np.full(n,np.nan),where=count>0)}
        for name,vals in stats.items():additions[f'{name}_{w}']=vals;predictors.append(f'{name}_{w}')
    context=context_cache if context_cache is not None else lifecycle_context(dates,e_monthly if e_monthly is not None else e,r,t,months,policy,e)
    for c in context:additions[c]=context[c].to_numpy()
    f=pd.concat([f,pd.DataFrame(additions,index=np.arange(n))],axis=1)
    predictors += [c for c in context if c not in ['device_status','device_status_reason']]
    f['device_known_asof']=known
    f['forecast_candidate']=known
    f['history_sufficient']=(f[f'valid_days_{window}']>=policy.history_min_valid_days)&(np.arange(n)>=window)
    f['forecast_eligible']=f.forecast_candidate & f.history_sufficient
    f['requires_fallback']=f.forecast_candidate & ~f.history_sufficient
    f['evaluation_eligible']=f.forecast_eligible & f.target_valid & f.recommended_period
    f['label_eligible']=f.evaluation_eligible
    f['asof_first_observation']=first
    f['asof_history_zero_days']=np.sum(valid&(values==0),axis=1)
    f['complete_features']=f[predictors].notna().all(axis=1)
    return f,predictors
