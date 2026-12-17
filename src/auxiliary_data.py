"""Normalize auxiliary monthly exports and construct publication-aware predictors.

Status and root cause are export snapshots, not historical event streams.
No auxiliary field changes a target or establishes complete reporting.
"""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from src.prepare_data import col, norm

ROOT = Path(__file__).resolve().parents[1]


def release_date(months, delay):
    return pd.to_datetime(months+'-01')+pd.offsets.MonthEnd(0)+pd.to_timedelta(delay,unit='D')


def classify(causes):
    text = causes.fillna('').str.lower().str.strip()
    return pd.Series(np.select([text.str.contains('remote'),text.str.contains(r'\bfault\b',regex=True),text.eq('')],['remote_request','fault','unknown'],default='other_support'),index=causes.index)


def normalize_ticket(d, meta):
    d = d.copy()
    d.columns = [col(c) for c in d]
    aliases = {'id':'ticket_id','charging_point':'com_id','charging_point_id':'com_id','charge_point_id':'com_id',
        'date_and_time_reported':'date_reported','closed_date':'date_closed','date_and_time_closed':'date_closed'}
    d = d.rename(columns=aliases)
    d['source_row'] = np.arange(2,len(d)+2)
    d['source_file'],d['report_month'] = meta['file'],meta['month']
    for c in ['ticket_id','com_id']:
        d[c] = norm(d[c])
    for c in ['date_reported','date_closed']:
        d[c+'_raw'] = d[c].astype('string')
        d[c] = pd.to_datetime(d[c],errors='coerce',dayfirst=meta['file'].lower().endswith('.csv'),format='mixed')
    d['ticket_type'] = classify(d.root_cause)
    d['is_communication_fault'] = d.ticket_type.eq('fault') & d.root_cause.fillna('').str.contains('communication|transmission',case=False,regex=True)
    d['empty_source_row'] = d[['ticket_id','com_id','date_reported_raw','date_closed_raw','status','root_cause']].isna().all(axis=1)
    d['timestamp_invalid'] = d.date_reported.isna()
    d['closure_invalid'] = d.date_closed.notna() & d.date_closed.lt(d.date_reported)
    d['closure_parse_failed'] = d.date_closed.isna() & d.date_closed_raw.notna()
    return d


def ingest_auxiliary(raw, audit, sessions, registry, delay=1):
    manifest = json.loads((ROOT/'config/v2_auxiliary_manifest.json').read_text())
    tickets,networks,logs,schemas = [],[],[],[]
    for meta in manifest:
        path = raw/meta['file']
        d = pd.read_csv(path) if path.suffix.lower()=='.csv' else pd.read_excel(path)
        schemas.append({**meta,'columns':list(map(str,d.columns)),'rows':len(d)})
        logs.append({**meta,'raw_rows':len(d),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
        if meta['kind']=='tickets': tickets.append(normalize_ticket(d,meta))
        else:
            d.columns=[col(c) for c in d]
            d=d.rename(columns={'local_authority_area':'local_authority'})
            d=d[['local_authority','tickets_raised','power_drawn_kwh','sessions','unit_count','average']].copy()
            d['source_row']=np.arange(2,len(d)+2)
            d['source_file'],d['report_month']=meta['file'],meta['month']
            networks.append(d)
    t=pd.concat(tickets,ignore_index=True)
    n=pd.concat(networks,ignore_index=True)
    # Preserve every snapshot. Same-ID conflicts are quarantined, not resolved
    # using a later snapshot which could rewrite earlier model inputs.
    signatures=['com_id','date_reported','date_closed','status','root_cause']
    duplicate=t.ticket_id.notna() & t.ticket_id.duplicated(keep=False)
    t.loc[duplicate].to_csv(audit/'duplicate_ticket_ids.csv',index=False)
    exact=t.ticket_id.notna() & t.duplicated(['report_month','ticket_id']+signatures)
    t.loc[exact].to_csv(audit/'duplicate_ticket_copies.csv',index=False)
    distinct=t.loc[~exact]
    conflicting=set(distinct.loc[distinct.ticket_id.notna() & distinct.ticket_id.duplicated(keep=False),'ticket_id'])
    within_conflict=distinct.ticket_id.notna() & distinct.duplicated(['report_month','ticket_id'],keep=False)
    conflicting_rows=set(distinct.index[within_conflict])
    t['quarantine_reason']=np.select([t.empty_source_row,t.index.isin(conflicting_rows),t.ticket_id.isna(),t.com_id.isna(),t.timestamp_invalid,exact],['empty_formatted_row','conflicting_ticket_id','missing_ticket_id','missing_device_id','invalid_reported_timestamp','exact_duplicate_copy'],default='')
    valid=t.quarantine_reason.eq('')
    t['usable_event']=valid
    t['available_date']=release_date(t.report_month,delay)
    # Root cause is only known from export; never backdate its classification.
    t['available_date']=pd.concat([t.available_date,t.date_reported.dt.normalize()],axis=1).max(axis=1)
    t['closure_available_date']=pd.concat([t.available_date,t.date_closed.dt.normalize()],axis=1).max(axis=1).where(t.date_closed.notna() & ~t.closure_invalid & ~t.closure_parse_failed)
    ids=set(sessions.com_id)|set(registry.com_id)
    t['matches_session_or_uptime_id']=t.com_id.isin(ids)
    t['matches_uptime_id']=t.com_id.isin(set(registry.com_id))
    t['matches_session_id']=t.com_id.isin(set(sessions.com_id))
    t['matches_registry_cpid']=t.com_id.isin(set(norm(registry.cpid))) if 'cpid' in registry else False
    t.loc[t.com_id.notna() & ~t.matches_session_or_uptime_id].to_csv(audit/'unmatched_ticket_devices.csv',index=False)
    t.groupby('report_month').agg(raw_rows=('source_row','size'),usable_rows=('usable_event','sum'),matched_rows=('matches_session_or_uptime_id','sum'),missing_ids=('com_id',lambda v:int(v.isna().sum()))).to_csv(audit/'ticket_monthly_matching.csv')
    t.to_csv(audit/'tickets_normalized.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    t.loc[~valid].to_csv(audit/'tickets_quarantined.csv',index=False)
    n.to_csv(audit/'network_normalized.csv',index=False)
    pd.DataFrame(logs).to_csv(audit/'auxiliary_ingestion_audit.csv',index=False)
    (audit/'auxiliary_schemas.json').write_text(json.dumps(schemas,indent=2))
    for c in ['root_cause','status','ticket_type']:
        t.groupby(['report_month',c],dropna=False).size().rename('rows').reset_index().to_csv(audit/f'ticket_{c}_distribution.csv',index=False)
    report={'raw_ticket_rows':len(t),'empty_formatted_rows':int(t.empty_source_row.sum()),'nonempty_ticket_rows':int((~t.empty_source_row).sum()),'exact_duplicate_copies':int(exact.sum()),'duplicate_id_rows':int(duplicate.sum()),'conflicting_ticket_ids':len(conflicting),
        'usable_ticket_rows':int(valid.sum()),'missing_reported_timestamps':int(t.date_reported.isna().sum()),'missing_closure_dates':int(t.date_closed.isna().sum()),
        'invalid_closure_order':int(t.closure_invalid.sum()),'closure_parse_failures':int(t.closure_parse_failed.sum()),
        'completed_without_closure':int((t.status.eq('Completed') & t.date_closed.isna()).sum()),
        'device_match_row_ratio':float(t.matches_session_or_uptime_id.mean()),'usable_device_match_row_ratio':float(t.loc[valid,'matches_session_or_uptime_id'].mean()),'device_match_unique_ratio':float(t.loc[t.com_id.notna()].groupby('com_id').matches_session_or_uptime_id.any().mean()),
        'ticket_only_device_ids':int(t.loc[valid & ~t.matches_session_or_uptime_id,'com_id'].nunique()),'ticket_types':t.ticket_type.value_counts().to_dict(),'usable_ticket_types':t.loc[valid,'ticket_type'].value_counts().to_dict()}
    (audit/'ticket_audit.json').write_text(json.dumps(report,indent=2))
    # Ignore blank formatted rows; authority rows are not network total rows.
    good=n.local_authority.notna() & pd.to_numeric(n.sessions,errors='coerce').notna()
    n.loc[~good].to_csv(audit/'network_ignored_rows.csv',index=False)
    n=n.loc[good].copy()
    for c in ['sessions','tickets_raised','unit_count','power_drawn_kwh','average']:
        n[c]=pd.to_numeric(n[c],errors='coerce')
    if n.duplicated(['report_month','local_authority']).any():
        raise ValueError('Duplicate authority totals require explicit reconciliation')
    totals=n.groupby('report_month').agg(summary_sessions=('sessions','sum'),summary_tickets=('tickets_raised','sum'),summary_units=('unit_count','sum'))
    totals=totals.join(sessions.groupby('report_month').size().rename('deduplicated_session_rows'))
    totals=totals.join(t.groupby('report_month').size().rename('raw_ticket_rows'))
    ingestion=pd.read_csv(audit/'ingestion_audit.csv')
    ingestion=ingestion.loc[ingestion.kind.eq('sessions')].copy()
    ingestion['valid_input_session_rows']=ingestion.raw_rows-ingestion.invalid_rows
    totals=totals.join(ingestion.set_index('month').valid_input_session_rows)
    totals=totals.join(t.loc[valid].groupby('report_month').size().rename('usable_ticket_rows'))
    totals['raw_session_difference']=totals.valid_input_session_rows-totals.summary_sessions
    totals['session_difference']=totals.deduplicated_session_rows-totals.summary_sessions
    totals['session_ratio']=totals.deduplicated_session_rows/totals.summary_sessions.replace(0,np.nan)
    totals['ticket_difference']=totals.raw_ticket_rows-totals.summary_tickets
    totals.to_csv(audit/'network_reconciliation.csv')
    return t,n


def causal_features(panel,tickets,registry,delay=1):
    """Strict monthly availability, no final status inputs; all rows retain masks."""
    result=panel[['com_id','reported_date']].copy()
    names=[f'fault_tickets_{w}d' for w in (7,30,90)]+[f'communication_faults_{w}d' for w in (7,30,90)]+['days_since_last_reported_fault','faults_without_known_closure','recent_reported_uptime','uptime_age_days','ticket_history_available']
    for name in names: result[name]=np.nan
    events=tickets.loc[tickets.usable_event].sort_values(['available_date','source_row'] if 'source_row' in tickets else ['available_date'])
    groups={k:g for k,g in events.groupby('com_id')}
    regs={k:g.sort_values('report_month') for k,g in registry.groupby('com_id')}
    first_release=tickets.available_date.min()
    for device,g in panel.groupby('com_id',sort=False):
        e=groups.get(device,events.iloc[:0])
        days=g.reported_date.to_numpy()
        reported=e.date_reported.to_numpy()
        releases=e.available_date.to_numpy()
        closures=e.closure_available_date.to_numpy()
        known=(releases[None,:]<days[:,None]) & (reported[None,:]<days[:,None])
        # Select the latest snapshot known at each cutoff for each ticket ID.
        # Later duplicate/corrected snapshots cannot rewrite earlier features.
        for _,positions in e.reset_index(drop=True).groupby('ticket_id').indices.items():
            if len(positions)>1:
                later=np.zeros(len(days),dtype=bool)
                for j in reversed(positions):
                    original=known[:,j].copy()
                    known[:,j] &= ~later
                    later |= original
        known &= e.ticket_type.eq('fault').to_numpy()[None,:]
        available=days>np.datetime64(first_release) if pd.notna(first_release) else np.zeros(len(days),dtype=bool)
        result.loc[g.index,'ticket_history_available']=available.astype(int)
        for w in (7,30,90):
            recent=known & (reported[None,:]>=days[:,None]-np.timedelta64(w,'D'))
            result.loc[g.index,f'fault_tickets_{w}d']=np.where(available,recent.sum(axis=1),np.nan)
            result.loc[g.index,f'communication_faults_{w}d']=np.where(available,(recent & e.is_communication_fault.to_numpy()[None,:]).sum(axis=1),np.nan)
        if len(e):
            age=(days[:,None]-reported[None,:])/np.timedelta64(1,'D')
            last=np.where(known,age,np.inf).min(axis=1)
            result.loc[g.index,'days_since_last_reported_fault']=np.where(np.isfinite(last),last,np.nan)
        unresolved=known & (np.isnat(closures)[None,:] | (closures[None,:]>=days[:,None]))
        result.loc[g.index,'faults_without_known_closure']=np.where(available,unresolved.sum(axis=1),np.nan)
        r=regs.get(device,registry.iloc[:0]).copy()
        if len(r):
            releases=release_date(r.report_month,delay).to_numpy()
            positions=np.searchsorted(releases,days,side='left')-1
            valid=positions>=0
            values=pd.to_numeric(r.reliability_pct,errors='coerce').to_numpy()
            ends=(pd.to_datetime(r.report_month+'-01')+pd.offsets.MonthEnd(0)).to_numpy()
            result.loc[g.index,'recent_reported_uptime']=np.where(valid,values[np.maximum(positions,0)],np.nan)
            result.loc[g.index,'uptime_age_days']=np.where(valid,(days-ends[np.maximum(positions,0)])/np.timedelta64(1,'D'),np.nan)
    return result,names


def evidence_report(panel,tickets,registry,audit):
    """Retrospective associations only; never a target correction rule."""
    daily=tickets.loc[tickets.usable_event & tickets.ticket_type.eq('fault')].copy()
    daily['reported_date']=daily.date_reported.dt.normalize()
    counts=daily.groupby(['com_id','reported_date']).size().rename('reported_fault_rows')
    q=panel.join(counts,on=['com_id','reported_date'])
    q['fault_reported_same_day']=q.reported_fault_rows.notna()
    q.groupby(['fault_reported_same_day','coverage_status']).agg(device_days=('com_id','size'),raw_sessions=('observed_session_rows','sum'),valid_target_days=('target_valid','sum'),mean_valid_sessions=('sessions_target','mean')).to_csv(audit/'fault_coverage_associations.csv')
    monthly=panel.groupby(['com_id','report_month']).agg(raw_sessions=('observed_session_rows','sum'),valid_days=('target_valid','sum'),inferred_zeros=('is_inferred_zero','sum')).reset_index()
    monthly=monthly.merge(registry[['com_id','report_month','reliability_pct']],on=['com_id','report_month'],how='left',validate='one_to_one')
    fault=daily.groupby(['com_id','report_month']).size().rename('fault_tickets')
    monthly=monthly.join(fault,on=['com_id','report_month'])
    monthly['uptime_band']=pd.cut(pd.to_numeric(monthly.reliability_pct,errors='coerce'),[-.01,50,90,99,100],include_lowest=True).astype('string').fillna('unknown')
    monthly.groupby('uptime_band',dropna=False).agg(device_months=('com_id','size'),session_rows=('raw_sessions','sum'),mean_sessions=('raw_sessions','mean'),fault_tickets=('fault_tickets','sum'),valid_days=('valid_days','sum')).to_csv(audit/'uptime_demand_associations.csv')
    monthly.to_csv(audit/'device_month_evidence.csv.gz',index=False,compression={'method':'gzip','mtime':0})

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(9,5))
    tickets.ticket_type.value_counts().plot.bar(ax=ax)
    ax.set_title('Ticket export rows by evidence category (not downtime)')
    fig.tight_layout();fig.savefig(audit/'v2_11_ticket_types.png',dpi=140);plt.close(fig)
    reconciliation=pd.read_csv(audit/'network_reconciliation.csv')
    fig,ax=plt.subplots(figsize=(11,5))
    reconciliation.set_index('report_month')[['summary_sessions','deduplicated_session_rows']].plot.bar(ax=ax)
    ax.set_title('Network summary totals versus detailed exported starts')
    fig.tight_layout();fig.savefig(audit/'v2_12_network_reconciliation.png',dpi=140);plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,5))
    ax.scatter(pd.to_numeric(monthly.reliability_pct,errors='coerce'),monthly.raw_sessions,s=4,alpha=.1)
    ax.set(xlabel='Reported monthly uptime (%)',ylabel='Recorded starts per device-month',title='Retrospective uptime/demand association; no causal conclusion')
    fig.tight_layout();fig.savefig(audit/'v2_13_uptime_demand.png',dpi=140);plt.close(fig)
