import unittest
import tempfile
from pathlib import Path
from dataclasses import replace
import numpy as np
import pandas as pd
from src.asof_history import Policy,session_events,frame_features,lifecycle_context
from src.model_data_v21 import NumericPreprocessor,MissingPolicy,select_training,shared_evaluation_keys,select_forecasts

class AsOfTests(unittest.TestCase):
    def fixture(self):
        dates=pd.date_range('2026-04-01','2026-07-31')
        g=pd.DataFrame({'com_id':'X','reported_date':dates,'sessions_target':1.,'target_valid':True,'recommended_period':True,'split':'train','label_ready_at':pd.Timestamp('2026-06-02')})
        s=pd.DataFrame({'com_id':['X'],'start_time':[pd.Timestamp('2026-05-15')],'reported_date':[pd.Timestamp('2026-05-15')],'report_month':['2026-05']})
        r=pd.DataFrame(columns=['com_id','report_month'])
        t=pd.DataFrame(columns=['com_id','report_month','date_reported'])
        return g,s,r,t
    def compute(self,g,s,r,t,scenario='monthly_report',window=30,policy=Policy()):
        em=session_events(s,'monthly_report',policy);e=session_events(s,scenario,policy)
        return frame_features(g,e,r,t,['2026-05','2026-06','2026-07'],scenario,window,policy,em)
    def test_exact_backdated_boundary_leak(self):
        g,s,r,t=self.fixture()
        correction=pd.DataFrame({'com_id':['X'],'start_time':[pd.Timestamp('2026-05-05')],'reported_date':[pd.Timestamp('2026-05-05')],'report_month':['2026-06']})
        for scenario in ['monthly_report','daily_feed']:
            a,cols=self.compute(g,s,r,t,scenario)
            b,_=self.compute(g,pd.concat([s,correction]),r,t,scenario)
            cutoff=a.reported_date.eq('2026-06-03')
            pd.testing.assert_frame_equal(a.loc[cutoff,cols],b.loc[cutoff,cols])
            row=b.loc[cutoff].iloc[0]
            self.assertTrue(np.isnan(row.lag_28));self.assertEqual(row.valid_days_30,16);self.assertEqual(row.mean_sessions_30,1/16)
        from src.lifecycle_data import build_panel
        from src.prepare_v21 import target_policies
        r['reliability_pct']=pd.Series(dtype=float)
        for name,dtype in [('usable_event',bool),('ticket_type',str),('is_communication_fault',bool),('ticket_id',str)]:t[name]=pd.Series(dtype=dtype)
        corrected=pd.concat([s,correction])
        retrospective=build_panel(corrected,r,['2026-05','2026-06','2026-07'])
        ready=target_policies(retrospective,corrected,r,t,Policy())
        row=ready.loc[ready.reported_date.eq('2026-05-10')].iloc[0]
        self.assertTrue(row.target_valid)
        self.assertEqual(row.label_ready_at,pd.Timestamp('2026-07-02'))

    def test_unpublished_registry_tickets_coverage(self):
        g,s,r,t=self.fixture();a,cols=self.compute(g,s,r,t)
        r2=pd.DataFrame({'com_id':['X'],'report_month':['2026-06']})
        t2=pd.DataFrame({'com_id':['X'],'report_month':['2026-06'],'date_reported':[pd.Timestamp('2026-05-01')]})
        b,_=self.compute(g,s,r2,t2)
        mask=a.reported_date.lt('2026-07-02')
        pd.testing.assert_frame_equal(a.loc[mask,cols],b.loc[mask,cols])
        policy=replace(Policy(),network_gaps=(('2026-05-15','2026-05-20','2026-07-02'),))
        c,_=self.compute(g,s,r,t,policy=policy)
        pd.testing.assert_frame_equal(a.loc[mask,cols],c.loc[mask,cols])
    def test_discovery_and_target_independence(self):
        g,s,r,t=self.fixture();a,cols=self.compute(g,s,r,t,'daily_feed')
        self.assertFalse(a.loc[a.reported_date.lt('2026-05-16'),'forecast_candidate'].any())
        g2=g.copy();g2['sessions_target']=np.nan;g2['target_valid']=False
        b,_=self.compute(g2,s,r,t,'daily_feed')
        pd.testing.assert_frame_equal(a[cols],b[cols]);pd.testing.assert_series_equal(a.forecast_candidate,b.forecast_candidate)
        self.assertTrue(b.forecast_candidate.any());self.assertFalse(b.evaluation_eligible.any())
    def test_scenarios_and_windows(self):
        g,s,r,t=self.fixture();a,ac=self.compute(g,s,r,t,'daily_feed');b,bc=self.compute(g,s,r,t)
        day=a.reported_date.eq('2026-05-16')
        self.assertEqual(a.loc[day,'lag_1'].iloc[0],1);self.assertTrue(b.loc[day,'lag_1'].isna().all())
        delayed,_=self.compute(g,s,r,t,policy=replace(Policy(),publication_delay_days=7))
        self.assertFalse(delayed.loc[delayed.reported_date.eq('2026-06-03'),'device_known_asof'].iloc[0])
        self.assertNotIn('mean_sessions_90',ac)
        self.assertIn('mean_sessions_90',self.compute(g,s,r,t,window=90)[1])
        # A 40-day-old session changes 90d statistics, never 30d session statistics.
        newer=s.copy();newer.start_time=pd.Timestamp('2026-06-15');newer.reported_date=pd.Timestamp('2026-06-15');newer.report_month='2026-06'
        x,xc=self.compute(g,newer,r,t,'daily_feed',30)
        y,_=self.compute(g,pd.concat([s,newer]),r,t,'daily_feed',30)
        mask=x.reported_date.eq('2026-07-20')
        sessioncols=[c for c in xc if not c.startswith(('status_','months_','historical_','recent_presence','consecutive_','days_since_last'))]
        pd.testing.assert_frame_equal(x.loc[mask,sessioncols],y.loc[mask,sessioncols])
    def test_registry_gap_lifecycle_and_ticket_only(self):
        months=pd.period_range('2025-09','2026-09',freq='M').astype(str).tolist()
        r=pd.DataFrame({'com_id':'X','report_month':months[:-3]})
        s=pd.DataFrame({'com_id':'X','report_month':months[:-3],'reported_date':pd.to_datetime([m+'-15' for m in months[:-3]])});s['start_time']=s.reported_date
        e=session_events(s,'monthly_report',Policy());dates=pd.DatetimeIndex(['2026-10-02'])
        c=lifecycle_context(dates,e,r,None,months,Policy());self.assertEqual(c.device_status.iloc[0],'INACTIVE')
        c=lifecycle_context(dates,e,r,None,months,replace(Policy(),registry_reliable=False));self.assertEqual(c.device_status.iloc[0],'UNKNOWN')
        r2=pd.concat([r,pd.DataFrame({'com_id':['X'],'report_month':['2026-09']})])
        c=lifecycle_context(dates,e,r2,None,months,Policy());self.assertNotEqual(c.device_status.iloc[0],'INACTIVE')
        empty=s.iloc[:0];t=pd.DataFrame({'com_id':['X'],'report_month':['2026-09'],'date_reported':[pd.Timestamp('2026-09-15')]})
        c=lifecycle_context(dates,session_events(empty,'monthly_report',Policy()),r.iloc[:0],t,months,Policy());self.assertEqual(c.device_status.iloc[0],'UNKNOWN')
        full=pd.DataFrame({'com_id':'X','report_month':months})
        c=lifecycle_context(dates,e,full,None,months,Policy());self.assertEqual(c.device_status.iloc[0],'ACTIVE')
    def test_future_registry_cannot_create_inactivity(self):
        g,s,r,t=self.fixture();before,_=self.compute(g,s,r,t)
        future=pd.DataFrame({'com_id':['X'],'report_month':['2026-07']})
        after,_=self.compute(g,s,future,t)
        pd.testing.assert_series_equal(before.device_status,after.device_status)
    def test_train_only_and_empty_columns(self):
        train=pd.DataFrame({'x':[1.,3.],'empty':[np.nan,np.nan]});test=pd.DataFrame({'x':[1000.,np.nan],'empty':[999.,np.nan]})
        pre=NumericPreprocessor(['x','empty']).fit(train)
        self.assertEqual(pre.fill.x,2);self.assertEqual(pre.fill['empty'],0)
        a=pre.transform(test);self.assertEqual(a.shape,(2,4));self.assertTrue(np.isfinite(a).all().all());self.assertEqual(a.x.iloc[1],2)
        self.assertTrue(pre.transform(test,'lightgbm').x.isna().any())
        with self.assertRaises(ValueError):NumericPreprocessor(['x','empty'],MissingPolicy(entirely_missing='error')).fit(train)
    def test_publication_loader_and_shared_keys(self):
        g,s,r,t=self.fixture();f,cols=self.compute(g,s,r,t,'daily_feed')
        manifest={'predictors':cols,'scenario':'daily_feed','version':'2.1','session_history_days':30}
        f.loc[f.reported_date.ge('2026-06-01'),'label_ready_at']=pd.Timestamp('2026-07-02')
        selected=select_training(f,manifest,'2026-07-01',None)
        self.assertGreater(len(selected),0)
        self.assertTrue(selected.reported_date.lt('2026-06-01').all());self.assertTrue(selected.label_ready_at.le('2026-07-01').all())
        short=select_training(f,manifest,'2026-07-01',30);self.assertTrue(short.empty)
        unknown=f.copy();unknown.loc[unknown.index[-1],'sessions_target']=np.nan;unknown.loc[unknown.index[-1],'target_valid']=False
        dates=[f.reported_date.iloc[-1]]
        self.assertEqual(len(select_forecasts(f,manifest,dates)),len(select_forecasts(unknown,manifest,dates)))
        keys=shared_evaluation_keys([(f,manifest),(unknown,manifest)],dates);self.assertTrue(keys.empty)
        unsafe={**manifest,'predictors':cols+['sessions_target']}
        with self.assertRaises(ValueError):select_training(f,unsafe,'2026-07-01')
    def test_future_device_population_and_scenario_guard(self):
        g,s,r,t=self.fixture();x,cols=self.compute(g,s,r,t,'daily_feed')
        gy=g.copy();gy.com_id='FUTURE'
        sy=s.copy();sy.com_id='FUTURE';sy.start_time=pd.Timestamp('2026-07-15');sy.reported_date=pd.Timestamp('2026-07-15');sy.report_month='2026-07'
        y,_=self.compute(gy,sy,r,t,'daily_feed')
        before=x.loc[x.reported_date.eq('2026-06-03')&x.forecast_candidate,'com_id'].tolist()
        full=pd.concat([x,y]);after=full.loc[full.reported_date.eq('2026-06-03')&full.forecast_candidate,'com_id'].tolist()
        self.assertEqual(before,after)
        monthly,mc=self.compute(g,s,r,t)
        m1={'version':'2.1','scenario':'daily_feed','session_history_days':30,'predictors':cols}
        m2={'version':'2.1','scenario':'monthly_report','session_history_days':30,'predictors':mc}
        with self.assertRaises(ValueError):shared_evaluation_keys([(x,m1),(monthly,m2)],['2026-06-03'])

    def test_small_export_and_loader_integration(self):
        from src.prepare_v21 import generate
        from src.model_data_v21 import load_features,prepare_origin
        g,s,r,t=self.fixture()
        g['report_month']=g.reported_date.dt.strftime('%Y-%m')
        g['observed_session_rows']=1
        g['target_conservative']=g.sessions_target
        r['reliability_pct']=pd.Series(dtype=float)
        for c in ['available_date','closure_available_date']:t[c]=pd.Series(dtype='datetime64[ns]')
        t['usable_event']=pd.Series(dtype=bool);t['ticket_type']=pd.Series(dtype=str)
        t['is_communication_fault']=pd.Series(dtype=bool);t['ticket_id']=pd.Series(dtype=str);t['source_row']=pd.Series(dtype=int)
        with tempfile.TemporaryDirectory() as directory:
            out=Path(directory)/'data';audit=Path(directory)/'results';out.mkdir();audit.mkdir()
            generate(s,r,t,g,['2026-05','2026-06','2026-07'],Policy(),out,audit)
            for scenario in ['daily_feed','monthly_report']:
                for window in (30,90):
                    f,m=load_features(out,scenario,window)
                    self.assertEqual(len(f),len(g));self.assertEqual(m['session_history_days'],window)
            f,m=load_features(out,'daily_feed',30)
            result=prepare_origin(f,m,'2026-07-01',['2026-07-01'],None)
            self.assertTrue(np.isfinite(result['X_train']).all().all())
            self.assertEqual(result['X_train'].shape[1],result['X_predict'].shape[1])
            self.assertTrue((out/'dynamic_lifecycle_monthly_report.csv.gz').is_file())

    def test_future_duplicate_does_not_remove_old_event(self):
        g,s,r,t=self.fixture();copy=s.copy();copy.report_month='2026-07'
        a,cols=self.compute(g,s,r,t);b,_=self.compute(g,pd.concat([copy,s]),r,t)
        pd.testing.assert_frame_equal(a[cols],b[cols])

if __name__=='__main__':unittest.main()
