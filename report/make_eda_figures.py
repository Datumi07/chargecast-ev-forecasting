"""Recreate EDA notebook plots and the activity-tier diagnostic from public CSVs.
Usage: python make_eda_figures.py /path/to/chargecast-ev-forecasting
"""
from pathlib import Path
import sys
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager, ticker
root=Path(sys.argv[1])
output=Path(__file__).resolve().parent/'figures'
output.mkdir(exist_ok=True)
for f in ['times.ttf','timesbd.ttf','timesi.ttf','timesbi.ttf']:
    if (output.parent / f).is_file():
        font_manager.fontManager.addfont(str(output.parent / f))
plt.rcParams.update({'font.family':'Times New Roman' if any(f.name == 'Times New Roman' for f in font_manager.fontManager.ttflist) else 'serif','font.size':10,'axes.titlesize':10.8,'axes.titleweight':'bold','axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'axes.axisbelow':True})
result=root/'results/benchmark_v21/released/comparison/daily_feed/baseline'
panels=pd.read_csv(result/'panels.csv').query("panel == 'v21'")
monthly=panels.query("month != 'all'").sort_values('month')
total=panels.query("month == 'all'").iloc[0]
profiles=pd.read_csv(root/'data/processed/lifecycle_v2_1/device_profiles_v21.csv')
rates=profiles.loc[profiles.valid_observation_days>=30,'mean_daily_sessions']
counts=pd.cut(rates,[0,.5,1,2,4,8,float('inf')],labels=['0–<0.5','0.5–<1','1–<2','2–<4','4–<8','8+'],right=False).value_counts(sort=False)
assert len(rates)==3670 and (rates<1).sum()==2237 and (rates>=4).sum()==160 and counts.sum()==len(rates)
teal,navy,grey,gold='#328675','#204D6C','#D4DAD9','#B67A18'
fig,(a,b)=plt.subplots(1,2,figsize=(8,3.6),gridspec_kw={'width_ratios':[1.15,1]})
x=np.arange(len(monthly)); base=np.zeros(len(x))
for data,color,label in [(monthly.n-monthly.zeros,navy,'Recorded positive (24.8%)'),(monthly.zeros,teal,'Inferred zero (21.4%)'),(monthly.missing,grey,'Unknown / masked (53.8%)')]:
    vals=np.array(data/monthly.rows)
    a.bar(x,vals,bottom=base,color=color,width=.77,label=label)
    base+=vals
a.set_xticks(x,pd.to_datetime(monthly.month).dt.strftime('%b\n%y'),fontsize=8.5)
a.set_ylim(0,1.05); a.set_yticks([0,.25,.5,.75,1]); a.yaxis.set_major_formatter(ticker.PercentFormatter(1)); a.set_ylabel('Share of device-days')
a.axvline(1.5,color='#A93226',lw=.9,ls='--'); a.text(1.7,.98,'Oct–Nov\nID drop',color='#A93226',fontsize=9,va='top',fontweight='bold'); a.set_title('(a) Monthly label status')
a.grid(axis='y',alpha=.25)
a.legend(frameon=False,loc='upper center',bbox_to_anchor=(.49,-.19),ncol=1,fontsize=8.5)
bars=b.bar(range(len(counts)),counts,width=.65,color=[teal,teal,navy,navy,gold,gold])
b.bar_label(bars,labels=[f'{n:,}' for n in counts],fontsize=10,padding=3)
b.set_xticks(range(len(counts)),counts.index,rotation=29,ha='right',fontsize=9)
b.set_ylabel('Number of devices'); b.set_xlabel('Mean starts per usable day'); b.set_ylim(0,1600); b.set_title('(b) Device usage distribution')
b.grid(axis='y',alpha=.25); b.text(.98,.96,'n = 3,670 devices',transform=b.transAxes,ha='right',va='top',fontsize=9)
fig.subplots_adjust(left=.08,right=.99,bottom=.28,top=.88,wspace=.42)
fig.savefig(output/'fig1_eda_panel_and_usage.pdf',bbox_inches='tight',pad_inches=.07)
plt.close(fig)
seg=pd.read_csv(result/'segments.csv').query("period == 'test' and model == 'lightgbm' and window == 90 and grouping == 'activity'").set_index('segment').loc[['<=0.5','(0.5,2]','>2']]
assert seg.n.sum()==39512
fig,a=plt.subplots(figsize=(6,2.25))
vals=seg.n/seg.n.sum()
bars=a.bar(range(3),vals,color=[teal,navy,gold],width=.46)
for ix,(_,row) in enumerate(seg.iterrows()):
    a.text(ix,vals.iloc[ix]+.018,f'{row.n:,.0f} ({vals.iloc[ix]:.1%})\nRMSE {row.rmse:.2f}',ha='center',va='bottom',fontsize=10)
a.set_xticks(range(3),['Quiet (≤0.5)','Moderate (0.5–2]','Active (>2)']); a.set_xlabel('Prior 30-day mean starts per usable day'); a.set_ylim(0,.68); a.yaxis.set_major_formatter(ticker.PercentFormatter(1)); a.set_ylabel('Share of matched days'); a.grid(axis='y',alpha=.25)
fig.tight_layout(); fig.savefig(output/'fig_activity_rq3.pdf',bbox_inches='tight'); plt.close(fig)
print('Verified charts:',counts.to_dict(),seg[['n','rmse']].to_dict())
