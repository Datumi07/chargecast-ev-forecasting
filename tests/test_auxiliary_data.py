import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from src.auxiliary_data import normalize_ticket, causal_features, classify
from src.lifecycle_data import build_panel, lifecycle, Rules


class AuxiliaryTests(unittest.TestCase):
    def fixture(self):
        raw=pd.DataFrame({'ID':[1,2,3], 'Charging point':[' x ','x','x'], 'Date reported':['10/01/2026 12:00','11/01/2026 12:00','12/01/2026 12:00'], 'Closed date':['20/03/2026 12:00',None,None], 'Status':['Completed','Completed','Completed'], 'Root cause':['CPS Fault - Transmission/Communication error','CPS Remote charge','CPS Fault - Connector broken/malfunction']})
        t=normalize_ticket(raw,{'file':'tickets.csv','month':'2026-01'})
        t['usable_event']=True
        t['available_date']=pd.Timestamp('2026-02-01')
        t['closure_available_date']=[pd.Timestamp('2026-03-20'),pd.NaT,pd.NaT]
        r=pd.DataFrame({'com_id':['X','X'],'report_month':['2026-01','2026-02'],'reliability_pct':[90,10]})
        p=pd.DataFrame({'com_id':['X']*65,'reported_date':pd.date_range('2026-01-01',periods=65)})
        return p,t,r

    def test_schema_and_ticket_types(self):
        p,t,r=self.fixture()
        self.assertEqual(t.com_id.tolist(),['X']*3)
        self.assertEqual(t.ticket_type.tolist(),['fault','remote_request','fault'])
        self.assertEqual(t.date_reported.iloc[0],pd.Timestamp('2026-01-10 12:00'))
        self.assertTrue(t.is_communication_fault.iloc[0])
        self.assertEqual(classify(pd.Series(['CPS Stuck Cable',None,'SEC Fault'])).tolist(),['other_support','unknown','fault'])

    def test_publication_and_future_closures(self):
        p,t,r=self.fixture()
        f,names=causal_features(p,t,r)
        self.assertTrue(f.loc[f.reported_date.le('2026-02-01'),'fault_tickets_90d'].isna().all())
        row=f[f.reported_date.eq('2026-02-02')].iloc[0]
        self.assertEqual(row.fault_tickets_30d,2)
        self.assertEqual(row.faults_without_known_closure,2)
        self.assertEqual(row.recent_reported_uptime,90)
        future=t.copy()
        future.loc[0,'closure_available_date']=pd.Timestamp('2026-04-10')
        future['status']='Awaiting parts'
        r2=r.copy();r2.loc[1,'reliability_pct']=100
        g,_=causal_features(p,future,r2)
        mask=f.reported_date.lt('2026-03-02')
        pd.testing.assert_frame_equal(f.loc[mask],g.loc[mask])
        self.assertNotIn('status',names)
        self.assertNotIn('date_closed',names)

    def test_later_snapshot_cannot_rewrite_earlier_features(self):
        p,t,r=self.fixture()
        later=t.iloc[[0]].copy()
        later['ticket_type']='remote_request'
        later['available_date']=pd.Timestamp('2026-03-01')
        f,_=causal_features(p,t,r)
        g,_=causal_features(p,pd.concat([t,later],ignore_index=True),r)
        mask=p.reported_date.lt('2026-03-02')
        pd.testing.assert_frame_equal(f.loc[mask],g.loc[mask])
        self.assertEqual(g.loc[g.reported_date.eq('2026-03-02'),'faults_without_known_closure'].iloc[0],1)

    def test_ticket_presence_does_not_validate_target(self):
        p,t,r=self.fixture()
        s=pd.DataFrame({'com_id':['Y'],'reported_date':[pd.Timestamp('2026-01-15')],'report_month':['2026-01']})
        reg=pd.DataFrame({'com_id':['Y'],'report_month':['2026-01']})
        obs=t[['com_id','report_month','date_reported']].rename(columns={'date_reported':'evidence_date'})
        panel=build_panel(s,reg,['2026-01'],observations=obs)
        self.assertIn('X',set(panel.com_id))
        self.assertTrue(panel.loc[panel.com_id.eq('X'),'sessions_target'].isna().all())
        without=build_panel(s,reg,['2026-01'])
        pd.testing.assert_series_equal(panel.loc[panel.com_id.eq('Y'),'sessions_target'].reset_index(drop=True),without.sessions_target.reset_index(drop=True))


if __name__=='__main__': unittest.main()
