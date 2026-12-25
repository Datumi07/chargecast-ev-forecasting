"""Read-only validation of real regenerated V2 artifacts."""
import hashlib
import json
from pathlib import Path
import subprocess
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]


def main():
    folder=ROOT/'data/processed/lifecycle_v2'
    audit=ROOT/'results/lifecycle_v2'
    from src.lifecycle_data import validate
    rules=json.loads((audit/'comparison.json').read_text())['rules']
    delay=rules['publication_delay_days']
    minimum=rules['min_valid_days']
    p=pd.read_csv(folder/'daily_panel_v2.csv.gz',dtype={'com_id':'string','sessions_target':'Int64','sessions_at_source_release':'Int64'},parse_dates=['reported_date','label_available_date'])
    validate(p)
    checks=['unique device-date keys, continuous calendar, integer/nonnegative nullable targets, raw/target reconciliation, inferred-zero mask']
    s=pd.read_csv(folder/'sessions_normalized_v2.csv.gz',dtype={'com_id':'string','report_month':'string'},parse_dates=['reported_date'],low_memory=False)
    r=pd.read_csv(folder/'registry_monthly_v2.csv',dtype={'com_id':'string','report_month':'string'})
    t=pd.read_csv(folder/'tickets_normalized_v2.csv.gz',dtype={'com_id':'string','ticket_id':'string','report_month':'string'},parse_dates=['date_reported','available_date','closure_available_date'])
    ticket_ids=set(t.loc[t.com_id.notna() & t.date_reported.notna(),'com_id'])
    assert set(p.com_id)==set(s.com_id)|set(r.com_id)|ticket_ids
    assert p.observed_session_rows.sum()==s.reported_date.between(p.reported_date.min(),p.reported_date.max()).sum()
    assert p.loc[p.observation_period.eq('before_first_observation'),'sessions_target'].isna().all()
    assert p.loc[p.coverage_status.eq('known_network_gap'),'sessions_target'].isna().all()
    checks.append('four-source ID union, raw session/day mass balance, pre-first-observation and network-gap masks')
    prof=pd.read_csv(folder/'device_profiles_v2.csv',dtype={'com_id':'string'})
    assert set(prof.com_id)==set(p.com_id)
    assert np.isclose(prof.total_sessions.sum(),p.sessions_target.sum())
    assert prof.valid_observation_days.sum()==p.target_valid.sum()
    checks.append('device profiles reconcile to daily labels and all devices retained')
    for name in ['data/processed/daily_panel.csv.gz','data/processed/registry_monthly.csv']:
        before=subprocess.check_output(['git','show','HEAD:'+name],cwd=ROOT)
        current=(ROOT/name).read_bytes()
        # CSV checkout newline conversion is allowed; gzip must match byte-for-byte.
        assert before==current if name.endswith('.gz') else before.replace(b'\r\n',b'\n')==current.replace(b'\r\n',b'\n')
    v1=pd.read_csv(ROOT/'data/processed/daily_panel.csv.gz',dtype={'com_id':'string','sessions_target':'Int64'},parse_dates=['reported_date'])
    matched=v1.merge(p[['com_id','reported_date','sessions_target','target_valid']],on=['com_id','reported_date'],suffixes=('_v1','_v2'),validate='one_to_one')
    assert len(matched)==len(v1)
    assert matched.sessions_target_v1.equals(matched.sessions_target_v2)
    assert matched.target_valid_v1.equals(matched.target_valid_v2)
    checks.append('every V1 device-day target and validity mask preserved in V2')
    checks.append('V1 panel byte-identical to HEAD; V1 registry identical modulo checkout newlines')
    devices=sorted(p.com_id.unique())
    selected=set(devices[::max(1,len(devices)//20)])
    for window in (30,90):
        f=pd.read_csv(folder/f'features_{window}d.csv.gz',dtype={'com_id':'string'},parse_dates=['reported_date'])
        cols=json.loads((folder/f'predictors_{window}d.json').read_text())
        assert len(f)==len(p) and f[['com_id','reported_date']].equals(p[['com_id','reported_date']])
        forbidden={'sessions_target','observed_session_rows','target_valid','device_status','status','label_available_date'}
        assert not (set(cols)&forbidden)
        if window==30: assert not any(c.endswith(('_90','_90d')) for c in cols)
        assert f.complete_features.equals(f[cols].notna().all(axis=1))
        for lag in (1,7,14,28):
            expected=p.groupby('com_id').sessions_at_source_release.shift(lag).astype(float)
            old_dates=p.groupby('com_id').reported_date.shift(lag)
            release=old_dates.dt.to_period('M').dt.end_time.dt.normalize()+pd.Timedelta(days=delay)
            expected=expected.where(release.lt(p.reported_date))
            assert np.allclose(f[f'lag_{lag}'],expected,equal_nan=True)
        # Independent explicit calendar slices, including all-missing windows.
        for device in selected:
            g=p[p.com_id.eq(device)].reset_index(drop=True)
            h=f[f.com_id.eq(device)].reset_index(drop=True)
            for i in (0,31,95,180,300,394):
                day=g.reported_date.iloc[i]
                for w in sorted({7,30,window}):
                    history=g.iloc[max(0,i-w):i]
                    release=history.reported_date.dt.to_period('M').dt.end_time.dt.normalize()+pd.Timedelta(days=delay)
                    values=history.loc[release.lt(day),'sessions_at_source_release'].dropna().astype(float)
                    assert h.loc[i,f'valid_days_{w}']==len(values)
                    mean=values.mean() if len(values)>=minimum else np.nan
                    assert np.isclose(h.loc[i,f'mean_sessions_{w}'],mean,equal_nan=True)
                    std=values.std() if len(values)>=max(2,minimum) else np.nan
                    assert np.isclose(h.loc[i,f'demand_std_{w}'],std,equal_nan=True)
        checks.append(f'{window}d feature schema, keys, allowlist, complete-feature mask, every exact-day lag and sampled independent rolling statistics')
    aux=pd.read_csv(folder/'auxiliary_features_v2.csv.gz',dtype={'com_id':'string'},parse_dates=['reported_date'])
    for device in selected:
        for day in pd.to_datetime(['2025-09-15','2025-10-02','2026-02-02','2026-09-30']):
            row=aux.loc[aux.com_id.eq(device)&aux.reported_date.eq(day)].iloc[0]
            known=t.loc[t.usable_event & t.com_id.eq(device)&t.available_date.lt(day)&t.date_reported.lt(day)].sort_values(['available_date','source_row']).drop_duplicates('ticket_id',keep='last')
            faults=known[known.ticket_type.eq('fault')]
            available=t.available_date.min()<day
            for w in (7,30,90):
                count=len(faults[faults.date_reported.ge(day-pd.Timedelta(days=w))]) if available else np.nan
                assert np.isclose(row[f'fault_tickets_{w}d'],count,equal_nan=True)
            no_closure=((faults.closure_available_date.isna()) | faults.closure_available_date.ge(day)).sum() if available else np.nan
            assert np.isclose(row.faults_without_known_closure,no_closure,equal_nan=True)
    checks.append('independent sampled as-of ticket counts and closure proxies; no final status predictors')
    fingerprints=pd.concat([pd.read_csv(audit/'ingestion_audit.csv'),pd.read_csv(audit/'auxiliary_ingestion_audit.csv')])
    assert len(fingerprints)==52
    for row in fingerprints.itertuples():
        assert hashlib.sha256((ROOT/'data/raw'/row.file).read_bytes()).hexdigest()==row.sha256
    checks.append('all 52 raw source fingerprints verified')
    report={'result':'passed','checks':checks,'device_days':len(p),'devices':int(p.com_id.nunique()),'raw_ticket_rows':len(t),'note':'Read-only artifact checks. Synthetic future-invariance tests are recorded separately. No models trained.'}
    (audit/'artifact_validation.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
