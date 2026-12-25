"""Separate lifecycle-aware reconstruction; never writes V1 artifacts."""
import argparse
from dataclasses import dataclass, asdict
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from src.prepare_data import col, norm

ROOT = Path(__file__).resolve().parents[1]
KEY = ['com_id', 'reported_date']

@dataclass(frozen=True)
class Rules:
    inactive_months: int = 3
    new_months: int = 6
    new_ratio: float = .8
    active_months: int = 9
    active_window: int = 13
    recent_months: int = 3
    recent_required: int = 2
    publication_delay_days: int = 1
    min_valid_days: int = 2
    network_gaps: tuple = (('2026-08-01', '2026-08-02'),)
    uncertain_dates: tuple = ('2025-10-26', '2026-03-29')

    def __post_init__(self):
        for name in ['inactive_months','new_months','active_months','active_window','recent_months','recent_required','min_valid_days']:
            if not isinstance(getattr(self,name),int) or getattr(self,name)<1:
                raise ValueError(f'{name} must be a positive integer')
        if not 0<=self.new_ratio<=1 or self.publication_delay_days<0:
            raise ValueError('Invalid consistency ratio or publication delay')
        if self.active_months>self.active_window or self.recent_required>self.recent_months:
            raise ValueError('Required month count exceeds its window')


def ingest(raw, audit):
    manifest = json.loads((ROOT / 'config/input_manifest.json').read_text())
    missing = [m['file'] for m in manifest if not (raw / m['file']).is_file()]
    if missing:
        raise FileNotFoundError('Missing original workbooks: ' + ', '.join(missing))
    sessions, registries, logs, exclusions = [], [], [], []
    for m in manifest:
        path = raw / m['file']
        print('Reading',m['file'],flush=True)
        d = pd.read_excel(path)
        d.columns = [col(c) for c in d]
        d = d.rename(columns={'charging_point_id':'com_id', 'consum':'energy_kwh', 'reliability':'reliability_pct'})
        d['source_row'] = np.arange(2, len(d)+2)
        d['source_file'], d['report_month'] = m['file'], m['month']
        d['com_id'] = norm(d.com_id)
        reason = pd.Series('', index=d.index)
        reason.loc[d.com_id.isna()] = 'missing_identifier'
        if m['kind'] == 'sessions':
            d['start_time'] = pd.to_datetime(d.start_time, errors='coerce')
            reason.loc[d.start_time.isna()] += '|invalid_timestamp'
            dc = next((c for c in ['duration_time','duration','unnamed_7'] if c in d), None)
            d['duration_raw'] = d[dc].astype('string') if dc else pd.NA
            cc = next((c for c in ['connector_id','connector'] if c in d), None)
            d['connector_id'] = norm(d[cc]) if cc else pd.NA
            for c in ['energy_kwh','amount']:
                d[c] = pd.to_numeric(d[c], errors='coerce')
            for c in ['site_name','charging_type','currency']:
                d[c] = d[c].astype('string').str.strip() if c in d else pd.NA
        bad = reason.ne('')
        exclusions.append(d.loc[bad].assign(exclusion_reason=reason[bad]))
        good = d.loc[~bad].copy()
        (sessions if m['kind']=='sessions' else registries).append(good)
        logs.append({**m,'raw_rows':len(d),'invalid_rows':int(bad.sum()),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
    s, r = pd.concat(sessions, ignore_index=True), pd.concat(registries, ignore_index=True)
    keys = ['com_id','start_time','site_name','charging_type','connector_id','currency','energy_kwh','amount','duration_raw']
    dup = s.duplicated(keys)
    exclusions.append(s.loc[dup].assign(exclusion_reason='duplicate_copy_v1_rule'))
    s = s.loc[~dup].copy()
    # Registry duplicates are not silently resolved: retain evidence and abort.
    conflict = r.duplicated(['com_id','report_month'], keep=False)
    pd.concat(exclusions, ignore_index=True).to_csv(audit/'excluded_records.csv', index=False)
    pd.DataFrame(logs).to_csv(audit/'ingestion_audit.csv', index=False)
    if conflict.any():
        r.loc[conflict].to_csv(audit/'registry_conflicts.csv', index=False)
        raise ValueError('Unresolved registry duplicates; see registry_conflicts.csv')
    s['reported_date'] = s.start_time.dt.normalize()
    s.loc[s.start_time.dt.strftime('%Y-%m').ne(s.report_month)].to_csv(audit/'timestamp_month_mismatches.csv',index=False)
    return s, r, sorted({m['month'] for m in manifest})


def lifecycle(s, r, months, cutoff, rules=Rules(), observations=None):
    """Monthly exports become available after month end plus configured delay."""
    cutoff = pd.Timestamp(cutoff)
    available = [m for m in months if pd.Period(m).end_time.normalize() + pd.Timedelta(days=rules.publication_delay_days) < cutoff]
    observations = observations if observations is not None else pd.DataFrame(columns=['com_id','report_month','evidence_date'])
    ids = sorted(set(s.com_id) | set(r.com_id) | set(observations.com_id))
    rows = []
    registry_groups = {k:g for k,g in r.groupby('com_id')}
    session_groups = {k:g for k,g in s.loc[s.report_month.isin(available) & s.reported_date.lt(cutoff)].groupby('com_id')}
    observation_groups = {k:g for k,g in observations.loc[observations.report_month.isin(available) & pd.to_datetime(observations.evidence_date).lt(cutoff)].groupby('com_id')}
    for device in ids:
        reg = set(registry_groups.get(device, r.iloc[:0]).report_month) & set(available)
        ss = session_groups.get(device, s.iloc[:0])
        ses = set(ss.report_month)
        other = set(observation_groups.get(device, observations.iloc[:0]).report_month)
        seen = sorted(reg | ses | other)
        status, reason = 'UNKNOWN', 'insufficient_or_ambiguous_history'
        first, last = (seen[0], seen[-1]) if seen else (None, None)
        since = [m for m in available if first and m >= first]
        ratio = len(seen)/len(since) if since else np.nan
        recent = available[-rules.recent_months:]
        # A month with any known reporting gap cannot establish absence.
        reliable = set(available)
        for a,b in rules.network_gaps:
            reliable -= set(pd.period_range(a,b,freq='M').astype(str))
        tail = available[-rules.inactive_months:]
        missing = 0
        for m in reversed(available):
            if m in seen: break
            missing += 1
        if seen and len(tail)==rules.inactive_months and not (set(tail)&set(seen)) and set(tail)<=reliable:
            status, reason = 'INACTIVE', 'absent_in_recent_reliably_observed_months_presumed'
        elif seen and first != months[0] and len(since)<=rules.new_months and ratio>=rules.new_ratio and last in recent:
            status, reason = 'NEW', 'recent_first_observation_consistent_presence_not_installation'
        elif len(set(seen)&set(available[-rules.active_window:]))>=rules.active_months and len(set(seen)&set(recent))>=rules.recent_required:
            status, reason = 'ACTIVE', 'established_and_recent_presence'
        last_session = ss.reported_date.max()
        rows.append(dict(com_id=device, device_status=status, device_status_reason=reason,
            first_seen=pd.Period(first).start_time if first else pd.NaT,
            last_seen=pd.Period(last).end_time.normalize() if last else pd.NaT,
            months_present=len(reg), months_with_sessions=len(ses), months_since_first_seen=len(since),
            presence_ratio=ratio, recent_presence_3m=len(set(seen)&set(available[-3:])),
            consecutive_missing_months=missing, days_since_last_session=(cutoff-last_session).days if pd.notna(last_session) else np.nan))
    return pd.DataFrame(rows)


def build_panel(s, r, months, rules=Rules(), observations=None, lifecycle_output=None):
    dates = pd.date_range(pd.Period(months[0]).start_time, pd.Period(months[-1]).end_time.normalize())
    observations = observations if observations is not None else pd.DataFrame(columns=['com_id','report_month','evidence_date'])
    ids = sorted(set(s.com_id)|set(r.com_id)|set(observations.com_id))
    p = pd.MultiIndex.from_product([ids,dates],names=KEY).to_frame(index=False)
    counts = s.groupby(KEY).size().rename('observed_session_rows')
    p = p.join(counts,on=KEY)
    p['observed_session_rows'] = p.observed_session_rows.fillna(0).astype(int)
    p['report_month'] = p.reported_date.dt.strftime('%Y-%m')
    source_month = s.groupby(KEY).report_month.max().rename('latest_source_month')
    p = p.join(source_month,on=KEY)
    release_month = p.report_month.where(p.latest_source_month.isna() | p.report_month.ge(p.latest_source_month.fillna(p.report_month)),p.latest_source_month)
    p['label_available_date'] = pd.to_datetime(release_month+'-01')+pd.offsets.MonthEnd(0)+pd.to_timedelta(rules.publication_delay_days,unit='D')
    p = p.drop(columns='latest_source_month')
    activity = s.groupby(['com_id','report_month']).size().rename('month_session_rows')
    p = p.join(activity,on=['com_id','report_month'])
    p['coverage_status'] = np.where(p.month_session_rows.gt(0),'assumed_observed','unknown_whole_month')
    # Registry is independent population evidence, never proof of complete daily logging.
    registry_start = r.assign(evidence_date=pd.to_datetime(r.report_month+'-01'))[['com_id','evidence_date']]
    registry_end = r.assign(evidence_date=pd.to_datetime(r.report_month+'-01')+pd.offsets.MonthEnd(0))[['com_id','evidence_date']]
    session_dates = s[['com_id','reported_date']].rename(columns={'reported_date':'evidence_date'})
    first = pd.concat([part for part in [registry_start,session_dates,observations[['com_id','evidence_date']]] if len(part)]).groupby('com_id').evidence_date.min()
    last = pd.concat([part for part in [registry_end,session_dates,observations[['com_id','evidence_date']]] if len(part)]).groupby('com_id').evidence_date.max()
    p['observation_period'] = np.select([p.reported_date.lt(p.com_id.map(first)),p.reported_date.gt(p.com_id.map(last))],['before_first_observation','after_last_observation'], default='within_observed_span')
    p.loc[p.observation_period.eq('before_first_observation'),'coverage_status'] = 'unknown_whole_month'
    boundary = p.reported_date.dt.is_month_start | p.reported_date.dt.is_month_end | p.reported_date.isin(pd.to_datetime(rules.uncertain_dates))
    p.loc[boundary,'coverage_status'] = 'uncertain_time_boundary'
    for a,b in rules.network_gaps:
        p.loc[p.reported_date.between(a,b),'coverage_status'] = 'known_network_gap'
    p['target_valid'] = p.coverage_status.eq('assumed_observed')
    p['sessions_target'] = p.observed_session_rows.where(p.target_valid).astype('Int64')
    initial = s.loc[s.reported_date.dt.strftime('%Y-%m').eq(s.report_month)].groupby(KEY).size().rename('initial_rows')
    p = p.join(initial,on=KEY)
    p['sessions_at_source_release'] = p.initial_rows.fillna(0).where(p.target_valid).astype('Int64')
    p = p.drop(columns='initial_rows')
    p['is_inferred_zero'] = p.target_valid & p.observed_session_rows.eq(0)
    p['zero_is_assumed'] = p.is_inferred_zero
    p['split'] = np.select([p.reported_date.lt('2026-07-01'),p.reported_date.lt('2026-09-01')],['train','validation'],default='test')
    p['recommended_period'] = p.reported_date.ge('2026-02-01')
    # Status changes only when a completed monthly export becomes available.
    pieces = []
    snapshots = []
    for day in dates:
        cutoff = day
        signature = tuple(m for m in months if pd.Period(m).end_time.normalize()+pd.Timedelta(days=rules.publication_delay_days)<cutoff)
        if not pieces or signature != previous:
            state = lifecycle(s,r,months,cutoff,rules,observations).set_index('com_id')
            snapshots.append(state.reset_index().assign(prediction_cutoff=cutoff))
        q = p.loc[p.reported_date.eq(day)].copy()
        q = q.join(state[['device_status','device_status_reason']],on='com_id')
        pieces.append(q)
        previous = signature
    p = pd.concat(pieces).sort_values(KEY).reset_index(drop=True)
    validate(p)
    if lifecycle_output is not None:
        save_csv(pd.concat(snapshots,ignore_index=True),lifecycle_output)
    return p


def validate(p):
    assert not p.duplicated(KEY).any()
    assert p[KEY].notna().all().all()
    assert p.groupby('com_id').reported_date.diff().dropna().eq(pd.Timedelta(days=1)).all()
    y = p.sessions_target.dropna()
    assert (np.isfinite(y.astype(float)) & y.ge(0) & y.mod(1).eq(0)).all()
    assert p.sessions_target.notna().equals(p.target_valid)
    assert p.loc[p.target_valid,'sessions_target'].eq(p.loc[p.target_valid,'observed_session_rows']).all()
    assert p.is_inferred_zero.equals(p.target_valid & p.observed_session_rows.eq(0))


def features(p, window, rules=Rules()):
    """Strict source-availability features; retrospective quality never leaks forward."""
    if window not in (30,90):
        raise ValueError('window must be 30 or 90')
    p = p.sort_values(KEY).reset_index(drop=True)
    validate(p)
    controls = ['sessions_target','target_valid','recommended_period','split'] + (['label_available_date'] if 'label_available_date' in p else [])
    out = p[KEY+controls].copy()
    predictors = ['weekday','month']
    out['weekday'],out['month'] = out.reported_date.dt.weekday,out.reported_date.dt.month
    parts = []
    for _,g in p.groupby('com_id',sort=False):
        f = out.loc[g.index].copy()
        y = g['sessions_at_source_release' if 'sessions_at_source_release' in g else 'sessions_target'].astype(float)
        # Freeze the initial calendar-month snapshot; late workbook corrections
        # remain in raw targets, never revise earlier predictive history.
        release = g.reported_date.dt.to_period('M').dt.end_time.dt.normalize()+pd.to_timedelta(rules.publication_delay_days,unit='D')
        for lag in (1,7,14,28):
            f[f'lag_{lag}'] = y.shift(lag).where(release.shift(lag).lt(g.reported_date))
            f[f'lag_{lag}_missing'] = f[f'lag_{lag}'].isna().astype(int)
        y_array = y.to_numpy()
        release_array = release.to_numpy()
        date_array = g.reported_date.to_numpy()
        for w in sorted({7,30,window}):
            positions = np.arange(len(g))[:,None]-np.arange(1,w+1)[None,:]
            clipped = np.maximum(positions,0)
            values = y_array[clipped]
            usable = (positions>=0) & (release_array[clipped]<date_array[:,None]) & np.isfinite(values)
            n = usable.sum(axis=1)
            sums = np.where(usable,values,0).sum(axis=1)
            means = np.divide(sums,n,out=np.full(len(g),np.nan),where=n>0)
            squares = np.where(usable,(values-means[:,None])**2,0).sum(axis=1)
            std = np.sqrt(np.divide(squares,n-1,out=np.full(len(g),np.nan),where=n>=max(2,rules.min_valid_days)))
            f[f'valid_days_{w}'] = n
            f[f'coverage_ratio_{w}'] = n/w
            f[f'missing_days_{w}'] = w-n
            f[f'mean_sessions_{w}'] = np.where(n>=rules.min_valid_days,means,np.nan)
            f[f'demand_std_{w}'] = std
            for name,condition in [('zero_day_ratio',values==0),('positive_day_ratio',values>0)]:
                f[f'{name}_{w}'] = np.divide((usable & condition).sum(axis=1),n,out=np.full(len(g),np.nan),where=n>0)
        f['history_window_available'] = np.arange(len(g))>=window
        f['label_eligible'] = f.target_valid & f.recommended_period & f.history_window_available
        parts.append(f)
    out = pd.concat(parts).sort_index()
    predictors += [c for c in out if c.startswith(('lag_','valid_days_','coverage_ratio_','missing_days_','mean_sessions_','demand_std_','zero_day_ratio_','positive_day_ratio_'))]
    out['complete_features'] = out[predictors].notna().all(axis=1)
    return out,predictors


def streaks(mask):
    runs, current = [], 0
    for value in mask:
        if value: current += 1
        elif current:
            runs.append(current)
            current = 0
    if current: runs.append(current)
    return runs


def profiles(p, state=None):
    rows = []
    for device,g in p.groupby('com_id',sort=False):
        y = g.sessions_target.astype(float)
        valid = y.dropna()
        positive = valid[valid>0]
        recent = y.iloc[-30:].dropna()
        historical = y.iloc[:-30].dropna()
        slope = np.polyfit(np.flatnonzero(y.notna()),valid,1)[0] if len(valid)>=2 else np.nan
        rows.append(dict(com_id=device,total_sessions=valid.sum() if len(valid) else np.nan,
            observed_session_rows_total=int(g.observed_session_rows.sum()),
            valid_observation_days=len(valid),missing_observation_days=int(y.isna().sum()),
            inferred_zero_count=int((valid==0).sum()),mean_daily_sessions=valid.mean(),median_daily_sessions=valid.median(),
            positive_day_ratio=(valid>0).mean(),zero_day_ratio=(valid==0).mean(),
            mean_sessions_on_positive_days=positive.mean(),longest_zero_streak=max(streaks(y.eq(0)),default=0),
            longest_missing_streak=max(streaks(y.isna()),default=0),demand_std=valid.std(),
            mean_sessions_7d=y.iloc[-7:].mean(),mean_sessions_30d=recent.mean(),mean_sessions_90d=y.iloc[-90:].mean(),
            recent_historical_difference=recent.mean()-historical.mean(),
            recent_historical_ratio=recent.mean()/historical.mean() if historical.mean()>0 else np.nan,
            demand_trend_slope=slope,coverage_ratio=y.notna().mean()))
    result = pd.DataFrame(rows)
    return result.merge(state,on='com_id',validate='one_to_one') if state is not None else result


def summary(p):
    y = p.sessions_target.astype(float)
    valid = y.dropna()
    zero = p['is_inferred_zero'] if 'is_inferred_zero' in p else p.zero_is_assumed
    prof = profiles(p)
    result = dict(devices=int(p.com_id.nunique()),device_days=len(p),valid_targets=len(valid),
        inferred_zeros=int(zero.sum()),inferred_zero_pct=100*zero.mean(),
        inferred_zero_pct_of_valid=100*zero.sum()/len(valid) if len(valid) else None,
        missing_targets=int(y.isna().sum()),missing_pct=100*y.isna().mean(),
        coverage_status=p.coverage_status.value_counts().to_dict(),mean_daily_sessions=valid.mean(),variance_daily_sessions=valid.var(),
        positive_day_ratio=(valid>0).mean(),zero_day_ratio=(valid==0).mean(),
        session_distribution=valid.quantile([0,.25,.5,.75,.9,.99,1]).to_dict(),
        per_device_mean_distribution=prof.mean_daily_sessions.quantile([0,.25,.5,.75,.9,1]).to_dict(),
        missing_streak_distribution=pd.Series([n for _,g in p.groupby('com_id') for n in streaks(g.sessions_target.isna())],dtype=float).value_counts().sort_index().to_dict())
    if 'device_status' in p:
        result['lifecycle_device_days'] = p.device_status.value_counts().to_dict()
    for w in (30,90):
        eligible = p.target_valid & p.recommended_period & p.groupby('com_id').cumcount().ge(w)
        result[f'eligible_{w}d'] = int(eligible.sum())
    return result


def save_csv(frame,path):
    frame.to_csv(path,index=False,lineterminator='\n',compression={'method':'gzip','mtime':0} if str(path).endswith('.gz') else None)


def figures(p, prof, destination, prefix, registry=None, sensitivity=None, retention=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    def save(number,title,draw):
        fig,ax = plt.subplots(figsize=(10,5))
        draw(ax)
        ax.set_title(title)
        fig.tight_layout()
        fig.savefig(destination/f'{prefix}_{number:02d}.png',dpi=140)
        plt.close(fig)
    if retention is not None:
        save(1,'Device retention',lambda ax: ax.bar(list(retention),list(retention.values())))
    if registry is not None:
        heat = registry.assign(present=1).pivot(index='com_id',columns='report_month',values='present').fillna(0)
        def heatmap(ax):
            ax.imshow(heat,aspect='auto',interpolation='nearest',vmin=0,vmax=1)
            ax.set_xticks(range(len(heat.columns)),heat.columns,rotation=60)
            ax.set_ylabel('Devices (sorted ID); registry presence')
        save(2,'Monthly independent registry presence',heatmap)
    if 'device_status' in prof:
        save(3,'Lifecycle at final available cutoff',lambda ax: prof.device_status.value_counts().plot.bar(ax=ax))
    save(4,'Retrospective coverage (device-days)',lambda ax: p.coverage_status.value_counts().plot.bar(ax=ax))
    save(5,'Daily valid session counts (log frequency)',lambda ax: ax.hist(p.sessions_target.dropna().astype(float),bins=60,log=True))
    save(6,'Per-device mean valid daily sessions',lambda ax: ax.hist(prof.mean_daily_sessions.dropna(),bins=50))
    save(7,'Per-device zero-day ratio (valid days only)',lambda ax: ax.hist(prof.zero_day_ratio.dropna(),bins=40))
    def runs(ax):
        for name,mask in [('missing',lambda y:y.isna()),('zero',lambda y:y.eq(0).fillna(False))]:
            values = [n for _,g in p.groupby('com_id') for n in streaks(mask(g.sessions_target))]
            ax.hist(values,bins=40,alpha=.5,label=name,log=True)
        ax.legend()
    save(8,'Missing and zero streak lengths (days)',runs)
    def histories(ax):
        observed = prof.dropna(subset=['mean_daily_sessions'])
        ids = [observed.sort_values('mean_daily_sessions').com_id.iloc[0],observed.sort_values('mean_daily_sessions').com_id.iloc[-1]] if len(observed) else []
        usable = prof.loc[prof.observed_session_rows_total.gt(0)]
        if len(usable): ids.append(usable.sort_values('missing_observation_days').com_id.iloc[-1])
        for flag in ['recently_first_observed','disappeared_recently']:
            if flag in usable and usable[flag].any(): ids.append(usable.loc[usable[flag],'com_id'].iloc[0])
        ids = list(dict.fromkeys(ids))
        for device in ids:
            g = p[p.com_id.eq(device)]
            ax.plot(g.reported_date,g.sessions_target.astype(float),label=device,alpha=.8)
        ax.legend()
    save(9,'Representative low-use, high-use and missing histories',histories)
    if sensitivity is not None:
        save(10,'Lifecycle heuristic sensitivity (not optimized)',lambda ax: sensitivity.set_index('scenario').plot.bar(stacked=True,ax=ax))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw',type=Path,default=ROOT/'data/raw')
    parser.add_argument('--baseline-only',action='store_true')
    parser.add_argument('--reuse-normalized',action='store_true',help='Reuse normalized core inputs only after checking all raw SHA256 fingerprints')
    parser.add_argument('--core-only',action='store_true',help='Synthetic/core tests only; omit auxiliary inputs explicitly')
    parser.add_argument('--config',type=Path)
    args = parser.parse_args()
    rules = Rules(**json.loads(args.config.read_text())) if args.config else Rules()
    audit = ROOT/'results/lifecycle_v2'
    audit.mkdir(parents=True,exist_ok=True)
    v1 = pd.read_csv(ROOT/'data/processed/daily_panel.csv.gz',dtype={'com_id':'string','sessions_target':'Int64'},parse_dates=['reported_date']).sort_values(KEY).reset_index(drop=True)
    stats = {'v1':summary(v1),'v2':None,'blocker':None,'rules':asdict(rules)}
    if args.baseline_only:
        stats['blocker'] = 'Baseline-only audit requested; V2 not regenerated by this invocation.'
        prof = profiles(v1)
        prof.to_csv(audit/'v1_profiles.csv',index=False)
        figures(v1,prof,audit,'v1',registry=pd.read_csv(ROOT/'data/processed/registry_monthly.csv',dtype={'com_id':'string'}),retention={'V1':v1.com_id.nunique()})
    else:
        if args.reuse_normalized:
            cache = ROOT/'data/processed/lifecycle_v2'
            fingerprints = pd.read_csv(audit/'ingestion_audit.csv')
            for row in fingerprints.itertuples():
                if hashlib.sha256((args.raw/row.file).read_bytes()).hexdigest()!=row.sha256:
                    raise ValueError('Raw input changed: '+row.file)
            s = pd.read_csv(cache/'sessions_normalized_v2.csv.gz',dtype={'com_id':'string','report_month':'string'},parse_dates=['start_time','reported_date'],low_memory=False)
            r = pd.read_csv(cache/'registry_monthly_v2.csv',dtype={'com_id':'string','report_month':'string'})
            months = sorted(fingerprints.month.unique())
        else:
            s,r,months = ingest(args.raw,audit)
        out = ROOT/'data/processed/lifecycle_v2'
        out.mkdir(parents=True,exist_ok=True)
        outside = ~s.reported_date.between(pd.Period(months[0]).start_time,pd.Period(months[-1]).end_time.normalize())
        s.loc[outside].assign(exclusion_reason='outside_manifest_panel_interval_retained_in_audit').to_csv(audit/'outside_panel_records.csv',index=False)
        print('Core normalization complete:',len(s),'sessions;',len(r),'registry rows',flush=True)
        observations = None
        tickets = None
        if not args.core_only:
            from src.auxiliary_data import ingest_auxiliary, causal_features, evidence_report
            tickets, network = ingest_auxiliary(args.raw,audit,s,r,rules.publication_delay_days)
            observations = tickets.loc[tickets.com_id.notna() & tickets.date_reported.notna(),['com_id','report_month','date_reported']].rename(columns={'date_reported':'evidence_date'})
        print('Building continuous union panel',flush=True)
        p = build_panel(s,r,months,rules,observations,out/'device_lifecycle_cutoffs_v2.csv')
        cutoff = p.reported_date.max()+pd.Timedelta(days=rules.publication_delay_days+1)
        state = lifecycle(s,r,months,cutoff,rules,observations)
        auxiliary = None
        if tickets is not None:
            print('Auditing auxiliary evidence',flush=True)
            evidence_report(p,tickets,r,audit)
            print('Building publication-aware auxiliary features',flush=True)
            auxiliary, auxiliary_predictors = causal_features(p,tickets,r,rules.publication_delay_days)
            save_csv(auxiliary,out/'auxiliary_features_v2.csv.gz')
            save_csv(tickets,out/'tickets_normalized_v2.csv.gz')
            save_csv(network,out/'network_summary_v2.csv')
        save_csv(s,out/'sessions_normalized_v2.csv.gz')
        prof = profiles(p,state)
        history = pd.concat([r[['com_id','report_month']].assign(registry=True),s[['com_id','report_month']].drop_duplicates().assign(session=True)] + ([observations[['com_id','report_month']].drop_duplicates().assign(ticket=True)] if observations is not None else [])).groupby(['com_id','report_month']).any().reset_index()
        save_csv(history,out/'presence_monthly_v2.csv')
        prof = prof.merge(history.groupby('com_id').apply(lambda g: ';'.join(g.report_month),include_groups=False).rename('monthly_presence_history'),on='com_id')
        # EDA flags use empirical quartiles; never exclude devices.
        prof['all_13_months_low_use'] = prof.months_present.eq(13) & prof.mean_daily_sessions.le(prof.mean_daily_sessions.quantile(.25))
        prof['intermittent_high_use'] = prof.months_with_sessions.lt(len(months)) & prof.mean_daily_sessions.ge(prof.mean_daily_sessions.quantile(.75))
        prof['declining_demand'] = prof.demand_trend_slope.lt(0)
        prof['recently_first_observed'] = prof.device_status.eq('NEW')
        prof['disappeared_recently'] = prof.consecutive_missing_months.ge(rules.inactive_months)
        save_csv(p,out/'daily_panel_v2.csv.gz')
        save_csv(prof,out/'device_profiles_v2.csv')
        save_csv(r,out/'registry_monthly_v2.csv')
        feature_coverage = []
        for w in (30,90):
            print('Building',w,'day features',flush=True)
            f,cols = features(p,w,rules)
            if auxiliary is not None:
                f = f.merge(auxiliary,on=KEY,validate='one_to_one')
                cols += [c for c in auxiliary_predictors if not c.endswith('90d') or w==90]
                f['complete_features'] = f[cols].notna().all(axis=1)
            save_csv(f,out/f'features_{w}d.csv.gz')
            (out/f'predictors_{w}d.json').write_text(json.dumps(cols,indent=2))
            feature_coverage.append(dict(history_days=w,eligible_labels=int(f.label_eligible.sum()),complete_feature_labels=int((f.label_eligible & f.complete_features).sum())))
        pd.DataFrame(feature_coverage).to_csv(audit/'feature_coverage.csv',index=False)
        stats['v2'] = summary(p)
        stats['v2']['lifecycle_final_cutoff'] = state.device_status.value_counts().to_dict()
        stats['v2']['profile_cutoff'] = str(cutoff.date())
        stats['recovered_devices'] = len(set(p.com_id)-set(v1.com_id))
        sensitivity = []
        for name,changes in [('default',{}),('inactive_2',{'inactive_months':2}),('inactive_4',{'inactive_months':4}),('new_70pct',{'new_ratio':.7}),('new_90pct',{'new_ratio':.9}),('active_8',{'active_months':8}),('active_10',{'active_months':10})]:
            counts = lifecycle(s,r,months,cutoff,Rules(**{**asdict(rules),**changes}),observations).device_status.value_counts().to_dict()
            sensitivity.append({'scenario':name,**counts})
        sensitivity = pd.DataFrame(sensitivity).fillna(0)
        sensitivity.to_csv(audit/'sensitivity.csv',index=False)
        figures(p,prof,audit,'v2',r,sensitivity,{'V1':v1.com_id.nunique(),'V2':p.com_id.nunique()})
    (audit/'comparison.json').write_text(json.dumps(stats,indent=2,default=lambda x:int(x) if isinstance(x,np.integer) else float(x),allow_nan=True)+'\n')
    lines = ['# V1 / V2 reconstruction comparison','',stats['blocker'] or 'Reconstruction completed; no forecasting benchmark performed.','', '| Metric | V1 | V2 |','|---|---:|---:|']
    for metric in ['devices','device_days','valid_targets','inferred_zeros','inferred_zero_pct','missing_targets','missing_pct','mean_daily_sessions','variance_daily_sessions','eligible_30d','eligible_90d']:
        lines.append(f"| {metric} | {stats['v1'][metric]} | {stats['v2'][metric] if stats['v2'] else 'unavailable'} |")
    lines += ['', 'Statistics are recalculated from artifacts. Full distributions are in comparison.json. Eligibility counts use valid labels, recommended dates and calendar lookback; they do not assert complete or available model features. V1 figures are labelled V1 and cannot establish V2 retention or lifecycle results.']
    (audit/'comparison.md').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
