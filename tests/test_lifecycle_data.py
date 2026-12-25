import unittest
from unittest.mock import patch
import tempfile
from pathlib import Path
import contextlib
import io
import json
from src import lifecycle_data as module
from dataclasses import replace
import numpy as np
import pandas as pd
from src.lifecycle_data import Rules, build_panel, lifecycle, features, profiles, validate


class LifecycleTests(unittest.TestCase):
    def setUp(self):
        self.months = pd.period_range('2025-09','2026-09',freq='M').astype(str).tolist()
        histories = {'low':self.months,'new':self.months[-4:], 'gone':self.months[:-3],
                     'return':[self.months[i] for i in [0,1,5,6,12]],
                     'busy':[self.months[i] for i in [0,2,4,6,8,12]]}
        records = []
        for device,months in histories.items():
            for m in months:
                for n in range(10 if device=='busy' else 1):
                    records.append((device,m,pd.Timestamp(m+'-15')+pd.Timedelta(minutes=n)))
        self.s = pd.DataFrame(records,columns=['com_id','report_month','start_time'])
        self.s['reported_date'] = self.s.start_time.dt.normalize()
        self.r = self.s[['com_id','report_month']].drop_duplicates().reset_index(drop=True)
        self.rules = replace(Rules(),network_gaps=())

    def test_lifecycle_edge_cases(self):
        state = lifecycle(self.s,self.r,self.months,'2026-10-02',self.rules).set_index('com_id')
        self.assertEqual(state.loc['low','device_status'],'ACTIVE')
        self.assertEqual(state.loc['new','device_status'],'NEW')
        self.assertEqual(state.loc['gone','device_status'],'INACTIVE')
        self.assertEqual(state.loc['return','device_status'],'UNKNOWN')
        self.assertEqual(state.loc['busy','device_status'],'UNKNOWN')
        gap = lifecycle(self.s,self.r,self.months,'2026-10-02').set_index('com_id')
        self.assertEqual(gap.loc['gone','device_status'],'UNKNOWN')

    def test_union_targets_and_profiles(self):
        registry = pd.concat([self.r,pd.DataFrame([['registry_only','2026-09']],columns=['com_id','report_month'])])
        s = pd.concat([self.s,pd.DataFrame([dict(com_id='session_only',report_month='2026-09',start_time=pd.Timestamp('2026-09-01'),reported_date=pd.Timestamp('2026-09-01')),dict(com_id='midmonth',report_month='2026-09',start_time=pd.Timestamp('2026-09-15'),reported_date=pd.Timestamp('2026-09-15'))])])
        p = build_panel(s,registry,self.months)
        self.assertEqual(set(p.com_id),set(s.com_id)|set(registry.com_id))
        self.assertTrue(p.loc[p.com_id.eq('midmonth') & p.reported_date.lt('2026-09-15'),'sessions_target'].isna().all())
        validate(p)
        partial = p[p.com_id.eq('session_only') & p.reported_date.eq('2026-09-01')].iloc[0]
        self.assertEqual(partial.observed_session_rows,1)
        self.assertTrue(pd.isna(partial.sessions_target))
        self.assertTrue(p.loc[p.com_id.eq('registry_only'),'sessions_target'].isna().all())
        gone = p[p.com_id.eq('gone')]
        self.assertGreater(gone.sessions_target.sum(),0)
        self.assertTrue(p.loc[p.coverage_status.eq('known_network_gap'),'sessions_target'].isna().all())
        new = p[p.com_id.eq('new') & p.reported_date.lt('2026-06-01')]
        self.assertTrue(new.sessions_target.isna().all())
        prof = profiles(p).set_index('com_id')
        self.assertLess(prof.loc['low','mean_daily_sessions'],.1)

    def test_future_invariance_and_calendar_features(self):
        p = build_panel(self.s,self.r,self.months,self.rules)
        # May is entirely unavailable at May 20; future additions cannot change features.
        future = pd.DataFrame([dict(com_id='low',report_month='2026-05',start_time=pd.Timestamp('2026-05-25'),reported_date=pd.Timestamp('2026-05-25'))])
        s2 = pd.concat([self.s,future])
        p2 = build_panel(s2,self.r,self.months,self.rules)
        a,cols = features(p[p.com_id.eq('low')].reset_index(drop=True),30,self.rules)
        b,_ = features(p2[p2.com_id.eq('low')].reset_index(drop=True),30,self.rules)
        mask = a.reported_date.le('2026-05-20')
        pd.testing.assert_frame_equal(a.loc[mask,cols],b.loc[mask,cols])
        pd.testing.assert_frame_equal(lifecycle(self.s,self.r,self.months,'2026-05-20'),lifecycle(s2,self.r,self.months,'2026-05-20'))
        row = a[a.reported_date.eq('2026-06-15')].iloc[0]
        self.assertEqual(row.lag_28,0)  # May 18; not previous valid row.
        self.assertTrue(pd.isna(row.lag_1))  # Current month not published.
        early = lifecycle(self.s,self.r,self.months,'2025-10-02').set_index('com_id')
        self.assertEqual(early.loc['low','device_status'],'UNKNOWN')

    def test_ingestion_audit_and_full_artifact_pipeline(self):
        # Fake workbook reads exercise normalization, duplicate exclusion and all
        # artifact writers without pretending these are actual V2 raw data.
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            raw, audit = root/'raw', root/'audit'
            raw.mkdir()
            audit.mkdir()
            manifest = json.loads((module.ROOT/'config/input_manifest.json').read_text())
            for item in manifest:
                (raw/item['file']).write_bytes(b'synthetic workbook placeholder')
            by_name = {item['file']:item for item in manifest}
            def workbook(path):
                m = by_name[path.name]
                if m['kind']=='sessions':
                    return pd.DataFrame({'Com ID':[' x ',' x ',None], 'Start Time':[m['month']+'-15']*3,
                                         'Energy kWh':[1]*3,'Amount':[1]*3})
                return pd.DataFrame({'Com ID':['x','registry_only'], 'CPID':['one','two']})
            with patch.object(module.pd,'read_excel',side_effect=workbook):
                s,r,months = module.ingest(raw,audit)
            self.assertEqual(len(s),13)
            self.assertEqual(set(r.com_id),{'X','REGISTRY_ONLY'})
            excluded = pd.read_csv(audit/'excluded_records.csv')
            self.assertEqual(len(excluded),26)
            p = build_panel(s,r,months)
            folder = root/'data/processed'
            folder.mkdir(parents=True)
            p.to_csv(folder/'daily_panel.csv.gz',index=False)
            with patch.object(module,'ROOT',root), patch.object(module,'ingest',return_value=(s,r,months)), patch('sys.argv',['lifecycle_data','--raw',str(raw),'--core-only']), contextlib.redirect_stdout(io.StringIO()):
                module.main()
            output = folder/'lifecycle_v2'
            self.assertTrue((output/'device_profiles_v2.csv').is_file())
            self.assertEqual(len(list((root/'results/lifecycle_v2').glob('v2_*.png'))),10)
            summary = json.loads((root/'results/lifecycle_v2/comparison.json').read_text())
            self.assertEqual(summary['v2']['devices'],2)
            for w in (30,90):
                self.assertTrue((output/f'features_{w}d.csv.gz').is_file())
                columns = json.loads((output/f'predictors_{w}d.json').read_text())
                self.assertNotIn('sessions_target',columns)

    def test_source_month_availability_and_window_bound(self):
        s=self.s[self.s.com_id.eq('low')].copy()
        r=self.r[self.r.com_id.eq('low')].copy()
        future=pd.DataFrame([dict(com_id='low',report_month='2026-03',start_time=pd.Timestamp('2026-01-20'),reported_date=pd.Timestamp('2026-01-20'))])
        a=build_panel(s,r,self.months,self.rules)
        b=build_panel(pd.concat([s,future]),r,self.months,self.rules)
        fa,cols=features(a,30,self.rules)
        fb,_=features(b,30,self.rules)
        mask=fa.reported_date.lt('2026-04-02')
        pd.testing.assert_frame_equal(fa.loc[mask,cols],fb.loc[mask,cols])
        self.assertNotIn('mean_sessions_90',cols)
        self.assertIn('mean_sessions_90',features(a,90,self.rules)[1])

    def test_missing_breaks_zero_streak(self):
        p = pd.DataFrame({'com_id':['x']*5,'sessions_target':[0,0,np.nan,0,0],
                          'observed_session_rows':[0]*5})
        result = profiles(p).iloc[0]
        self.assertEqual(result.longest_zero_streak,2)
        self.assertEqual(result.valid_observation_days,4)


if __name__ == '__main__':
    unittest.main()
