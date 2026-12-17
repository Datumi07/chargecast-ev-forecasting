"""Publication-aware selection and train-only numeric preprocessing; no models."""
from dataclasses import dataclass
import json
from pathlib import Path
import numpy as np
import pandas as pd

KEY=['com_id','reported_date']

@dataclass(frozen=True)
class MissingPolicy:
    numeric_strategy:str='median'
    entirely_missing:str='constant_zero'
    add_indicators:bool=True


class NumericPreprocessor:
    """Stable dimensions, fitted only on loader-selected training rows."""
    def __init__(self,columns,policy=MissingPolicy()):self.columns=list(columns);self.policy=policy
    def fit(self,training):
        if not len(training):raise ValueError('No published eligible training labels at this fitting origin')
        if self.policy.numeric_strategy not in ('median','mean') or self.policy.entirely_missing not in ('constant_zero','error'):
            raise ValueError('Unsupported missing-feature policy')
        a=training[self.columns].astype(float)
        if np.isinf(a.to_numpy()).any():raise ValueError('Infinite training predictor')
        self.empty_columns=a.columns[a.isna().all()].tolist()
        if self.empty_columns and self.policy.entirely_missing=='error':raise ValueError('Entirely missing training columns: '+str(self.empty_columns))
        self.fill=getattr(a,self.policy.numeric_strategy)().fillna(0)
        self.indicator_columns=[c for c in self.columns if c not in ('weekday','month') and not c.startswith('status_') and not c.endswith('_missing') and c+'_missing' not in self.columns] if self.policy.add_indicators else []
        self.output_columns=self.columns+[c+'__missing' for c in self.indicator_columns]
        self.fitted_rows=len(training)
        return self
    def transform(self,data,model='ridge'):
        if not hasattr(self,'fill'):raise ValueError('Fit preprocessing on eligible training rows first')
        if model not in ('ridge','poisson','lightgbm'):raise ValueError('Unknown model family')
        a=data[self.columns].astype(float)
        if np.isinf(a.to_numpy()).any():raise ValueError('Infinite predictor')
        output=a.copy() if model=='lightgbm' else a.fillna(self.fill)
        if self.policy.add_indicators:
            output=pd.concat([output,a[self.indicator_columns].isna().astype(int).set_axis([c+'__missing' for c in self.indicator_columns],axis=1)],axis=1)
        if model!='lightgbm' and not np.isfinite(output.to_numpy()).all():raise ValueError('Non-finite imputed predictors')
        if list(output)!=self.output_columns:raise ValueError('Feature dimensions changed')
        return output


def load_features(folder,scenario,window):
    folder=Path(folder)
    if scenario not in ('daily_feed','monthly_report') or window not in (30,90):raise ValueError('Invalid scenario/window')
    manifest_path=folder/scenario/f'predictors_{window}d.json'
    feature_path=folder/scenario/f'features_{window}d.csv.gz'
    if (folder/'FREEZE.json').exists():
        import hashlib
        freeze=json.loads((folder/'FREEZE.json').read_text())
        for path in [manifest_path,feature_path]:
            with path.open('rb') as stream: actual=hashlib.file_digest(stream,'sha256').hexdigest()
            if actual!=freeze['artifacts'][path.relative_to(folder).as_posix()]['sha256']:raise ValueError('Frozen artifact changed: '+str(path))
    manifest=json.loads(manifest_path.read_text())
    if manifest['version']!='2.1' or manifest['scenario']!=scenario or manifest['session_history_days']!=window:raise ValueError('Scenario/version mismatch')
    f=pd.read_csv(folder/scenario/f'features_{window}d.csv.gz',dtype={'com_id':'string'},parse_dates=['reported_date','label_ready_at'])
    validate_frame(f,manifest)
    return f,manifest


def validate_frame(f,manifest):
    if manifest.get('version')!='2.1' or manifest.get('scenario') not in ('daily_feed','monthly_report') or manifest.get('session_history_days') not in (30,90):raise ValueError('Not a V2.1 scenario manifest')
    if not f.scenario.eq(manifest['scenario']).all() or not f.session_history_days.eq(manifest['session_history_days']).all():raise ValueError('Mixed scenario/window frame')
    columns=manifest['predictors']
    forbidden={'is_inferred_zero','zero_is_assumed','label_available_date','conservative_zero_withheld','registry_present','coverage_status','observation_period','month_session_rows','scenario','session_history_days','prediction_cutoff','forecast_candidate','forecast_eligible','device_known_asof','history_sufficient','requires_fallback','recommended_period','split','device_status','device_status_reason','sessions_target','target_valid','label_ready_at','target_conservative','evaluation_eligible','label_eligible','observed_session_rows','asof_first_observation','complete_features'}
    if forbidden&set(columns) or len(set(columns))!=len(columns):raise ValueError('Unsafe predictor allowlist')
    if set(columns)-set(f):raise ValueError('Missing allowed predictors')
    if not pd.to_datetime(f.prediction_cutoff).eq(f.reported_date).all():raise ValueError('Feature cutoff differs from prediction date')
    if manifest['session_history_days']==30 and any(c.endswith(('_90','_90d')) for c in columns):raise ValueError('90-day session predictor in 30-day configuration')
    if f.duplicated(KEY).any():raise ValueError('Duplicate evaluation key')
    if f[KEY].isna().any().any():raise ValueError('Missing key')
    if not f.groupby('com_id').reported_date.diff().dropna().eq(pd.Timedelta(days=1)).all():raise ValueError('Noncontinuous feature calendar')
    if not f.sessions_target.notna().equals(f.target_valid):raise ValueError('Invalid retrospective target mask')
    if not f.loc[f.forecast_eligible,'forecast_candidate'].all():raise ValueError('Unknown forecast candidate')


def select_training(f,manifest,fit_origin,training_days=None,target_policy='baseline'):
    """Training duration is independent of predictor history and prediction date."""
    validate_frame(f,manifest)
    origin=pd.Timestamp(fit_origin)
    label='sessions_target' if target_policy=='baseline' else 'target_conservative' if target_policy=='conservative' else None
    if label is None:raise ValueError('Unknown target policy')
    mask=f.reported_date.lt(origin)&f.label_ready_at.le(origin)&f.forecast_eligible&f.recommended_period&f[label].notna()
    if training_days is not None:
        if training_days<1:raise ValueError('training_days must be positive or None')
        mask &= f.reported_date.ge(origin-pd.Timedelta(days=training_days))
    selected=f.loc[mask].copy();selected['y_selected']=selected[label]
    return selected


def select_forecasts(f,manifest,prediction_dates,method='history'):
    """Prediction population is independent of future evaluation ground truth."""
    validate_frame(f,manifest)
    if method not in ('history','fallback'):raise ValueError('Unknown method eligibility policy')
    dates=pd.DatetimeIndex(pd.to_datetime(prediction_dates))
    mask=f.reported_date.isin(dates)&(f.forecast_eligible if method=='history' else f.forecast_candidate)
    return f.loc[mask].copy()


def evaluation_keys(f,manifest,prediction_dates,target_policy='baseline',method='history'):
    candidates=select_forecasts(f,manifest,prediction_dates,method)
    label='sessions_target' if target_policy=='baseline' else 'target_conservative' if target_policy=='conservative' else None
    if label is None:raise ValueError('Unknown target policy')
    return candidates.loc[candidates.recommended_period & candidates[label].notna(),KEY].sort_values(KEY).reset_index(drop=True)


def shared_evaluation_keys(frames,dates,target_policy='baseline',method='history',target_policies=None,allow_scenario_comparison=False):
    """Explicit intersection for fair model/target-policy comparisons."""
    if len({manifest['scenario'] for _,manifest in frames})>1 and not allow_scenario_comparison:raise ValueError('Cannot mix forecasting scenarios in a benchmark')
    keys=None
    for i,(f,manifest) in enumerate(frames):
        selected_policy=target_policies[i] if target_policies is not None else target_policy
        k=evaluation_keys(f,manifest,dates,selected_policy,method)
        keys=k if keys is None else keys.merge(k,on=KEY,validate='one_to_one')
    return keys.sort_values(KEY).reset_index(drop=True)


def prepare_origin(f,manifest,fit_origin,prediction_dates,training_days=None,model='ridge',target_policy='baseline',missing_policy=None):
    """Smoke-test/handoff helper; fits preprocessing only, never an estimator."""
    dates=pd.DatetimeIndex(pd.to_datetime(prediction_dates))
    if (dates<pd.Timestamp(fit_origin)).any():raise ValueError('Model fitting origin follows prediction date')
    train=select_training(f,manifest,fit_origin,training_days,target_policy)
    candidates=select_forecasts(f,manifest,dates)
    missing_policy=missing_policy or MissingPolicy(**manifest.get('missing_policy',{}))
    pre=NumericPreprocessor(manifest['predictors'],missing_policy).fit(train)
    return {'training':train,'candidates':candidates,'preprocessor':pre,'X_train':pre.transform(train,model),'X_predict':pre.transform(candidates,model),'evaluation_keys':evaluation_keys(f,manifest,dates,target_policy)}
