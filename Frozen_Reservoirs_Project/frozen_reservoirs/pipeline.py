"""Frozen Reservoirs: end-of-day retrospective seven-day mean flow forecasts."""
from pathlib import Path
import json, hashlib, platform
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.metrics import mean_squared_error,mean_absolute_error,r2_score
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parent
RAW=ROOT/'data/raw'; RES=ROOT/'results'; RES.mkdir(exist_ok=True)
def load():
    ids=json.loads((RAW/'selected.json').read_text()); frames=[]; audits=[];snow_audits=[]
    for gid in ids:
        path=RAW/(gid+'_lump_cida_forcing_leap.txt')
        f=pd.read_csv(path,sep=r'\s+',skiprows=3)
        # CAMELS forcing header drainage area is square meters, not square kilometers.
        area=float(path.read_text().splitlines()[2])/1e6
        topo=pd.read_csv(RAW/'camels_topo.txt',sep=';',dtype={'gauge_id':str}).set_index('gauge_id')
        assert .8 < area/float(topo.loc[gid,'area_gages2']) < 1.2,'Drainage-area unit or source mismatch'
        f.index=pd.to_datetime(dict(year=f.Year,month=f.Mnth,day=f.Day))
        assert f.index.is_unique
        f=f.reindex(pd.date_range(f.index.min(),f.index.max()))
        f=f.rename(columns={'prcp(mm/day)':'prcp','tmax(C)':'tmax','tmin(C)':'tmin','srad(W/m2)':'srad','vp(Pa)':'vp','dayl(s)':'dayl','swe(mm)':'swe'})
        f=f[['prcp','tmax','tmin','srad','vp','dayl','swe']].replace([-999,-9999],np.nan)
        for c in ['prcp','srad','vp','dayl','swe']: f.loc[f[c]<0,c]=np.nan
        q=pd.read_csv(RAW/(gid+'_streamflow_qc.txt'),sep=r'\s+',header=None,names=['id','year','month','day','cfs','flag'],dtype={'id':str,'flag':str})
        q.index=pd.to_datetime(q[['year','month','day']]); assert q.index.is_unique
        f['q']=q.cfs.where(q.cfs>=0)*0.028316846592*86400/(area*1e6)*1000
        audits.append(dict(basin=gid,days=len(f),area_km2=area,q_missing=int(f.q.isna().sum()),swe_missing=int(f.swe.isna().sum()),swe_min=f.swe.min(),swe_max=f.swe.max(),swe_nonzero=int((f.swe>0).sum()),swe_unique=f.swe.nunique(),flags=q.flag.value_counts().to_dict()))
        # CAMELS forcing SWE is audited above, not silently used as zero snow.
        point=RAW/(gid+'_daymet_point_swe.csv')
        lines=point.read_text().splitlines();header=next(i for i,line in enumerate(lines) if line.startswith('year,yday,'))
        s=pd.read_csv(point,skiprows=header)
        s.index=pd.to_datetime(s.year.astype(str)+'-01-01')+pd.to_timedelta(s.yday-1,unit='D')
        assert s.index.is_unique
        values=s['swe (kg/m^2)'].where(s['swe (kg/m^2)']>=0)
        f['swe']=values.reindex(f.index) # 1 kg/m2 water = 1 mm.
        missing=f.index[f.swe.isna()]
        assert all(x.is_leap_year and x.month==12 and x.day==31 for x in missing),'Unexpected SWE missing dates'
        assert f.loc[f.index<'2000-01-01','swe'].nunique()>100
        maurer=pd.read_csv(next(RAW.glob('maurer_'+gid+'*')),sep=r'\s+',skiprows=3)
        snow_audits.append(dict(basin=gid,source='ORNL Daymet V4 R1 gauge-coordinate pixel',days=len(f),missing=int(f.swe.isna().sum()),missing_dates=';'.join(x.strftime('%Y-%m-%d') for x in missing),minimum=f.swe.min(),maximum=f.swe.max(),nonzero=int((f.swe>0).sum()),unique=f.swe.nunique(),maurer_max=maurer['SWE(mm)'].max(),jan1_absolute_change_mean=f.swe.diff().loc[(f.index.month==1)&(f.index.day==1)].abs().mean()))
        f['basin']=gid;f['date']=f.index;frames.append(f)
    pd.DataFrame(audits).to_csv(RES/'raw_audit.csv',index=False)
    pd.DataFrame(snow_audits).to_csv(RES/'alternative_swe_audit.csv',index=False)
    return pd.concat(frames).reset_index(drop=True)
def engineer(raw):
    frames=[]
    # Do not silently treat unavailable SWE as valid zero snow.
    valid_swe=raw.swe.max()>1 and raw.swe.nunique()>100
    for gid,g in raw.groupby('basin',sort=True):
        g=g.set_index('date').copy();g['temp']=(g.tmin+g.tmax)/2
        for c in ['q','prcp','temp']:
            for w in [7,30]: g[f'{c}_mean{w}']=g[c].rolling(w,min_periods=w).mean()
        g['q_lag1']=g.q.shift(1);g['q_lag7']=g.q.shift(7)
        g['sin_doy']=np.sin(2*np.pi*g.index.dayofyear/365.25);g['cos_doy']=np.cos(2*np.pi*g.index.dayofyear/365.25)
        if valid_swe:
            g['snow_storage']=g.swe;g['snow_change7']=g.swe-g.swe.shift(7)
        else:
            # Explicit fallback: causal, uncalibrated temperature-index storage proxy.
            # Adds memory beyond the 30-day base features; this is NOT measured SWE.
            store=0.; vals=[]
            for p,t in zip(g.prcp,g.temp):
                if not np.isfinite(p+t):store=np.nan
                else:store=max(0.,store+(p if t<=0 else 0.)-3.*max(t,0.))
                vals.append(store)
            g['snow_storage']=vals;g['snow_change7']=g.snow_storage-g.snow_storage.shift(7)
        g['target']=pd.concat([g.q.shift(-k) for k in range(1,8)],axis=1).mean(axis=1,skipna=False)
        g['target_end']=g.index+pd.Timedelta(days=7)
        g['date']=g.index;frames.append(g)
    d=pd.concat(frames).reset_index(drop=True)
    base=['q','q_lag1','q_lag7','q_mean7','q_mean30','prcp','prcp_mean7','prcp_mean30','temp','temp_mean7','temp_mean30','tmin','tmax','srad','vp','dayl','sin_doy','cos_doy']
    # Fixed basin one-hot features encode known catchments, not held-out-basin generalization.
    onehot=pd.get_dummies(d.basin,prefix='basin',dtype=float);d=pd.concat([d,onehot],axis=1);base+=list(onehot.columns)
    snow=['snow_storage','snow_change7'];d=d.dropna(subset=base+snow+['target']).copy()
    d['split']='purged'
    d.loc[d.target_end<'2000-01-01','split']='train'
    d.loc[(d.date>='2000-01-01')&(d.target_end<'2005-01-01'),'split']='validation'
    d.loc[d.date>='2005-01-01','split']='test'
    assert len(d)>=10000 and len(base)>=5
    for a,b in [('train','validation'),('validation','test')]:
        assert d.loc[d.split==a,'target_end'].max()<d.loc[d.split==b,'date'].min()
    return d,base,snow,valid_swe
def score(y,p):
    return dict(RMSE=float(np.sqrt(mean_squared_error(y,p))),MAE=float(mean_absolute_error(y,p)),NSE=float(r2_score(y,p)),bias=float(np.mean(p-y)))
def models():
    return {'linear':[{}], 'random_forest':[{'min_samples_leaf':5},{'min_samples_leaf':20}], 'hist_gradient_boosting':[{'max_leaf_nodes':15},{'max_leaf_nodes':31}]}
def make(name,params):
    if name=='linear':return make_pipeline(StandardScaler(),LinearRegression())
    if name=='random_forest':return RandomForestRegressor(n_estimators=150,max_features=0.8,n_jobs=4,random_state=42,**params)
    return HistGradientBoostingRegressor(max_iter=200,learning_rate=0.05,l2_regularization=1,early_stopping=False,random_state=42,**params)
def run():
    raw=load();d,base,snow,valid=engineer(raw)
    d.to_csv(RES/'model_table.csv.gz',index=False)
    d.groupby(['basin','split']).size().rename('samples').to_csv(RES/'sample_counts.csv')
    raw.groupby('basin')[['q','prcp','temp' if 'temp' in raw else 'tmax','swe']].describe().to_csv(RES/'descriptive_statistics.csv')
    tr=d[d.split=='train'].copy(); va=d[d.split=='validation'].copy(); te=d[d.split=='test'].copy()
    records=[]; decisions=[]; fitted={};shared_params={}
    with threadpool_limits(limits=4):
        for abl,cols in [('without_snow',base),('with_snow',base+snow)]:
            for name,grid in models().items():
                candidates=[]
                for params in grid:
                    m=make(name,params);m.fit(tr[cols],tr.target)
                    p=np.maximum(0,m.predict(va[cols]));s=score(va.target,p)
                    decisions.append(dict(ablation=abl,model=name,parameters=params,**s));candidates.append((s['RMSE'],m,params))
                if abl=='without_snow':
                    _,m,params=min(candidates,key=lambda x:x[0]);shared_params[name]=params
                else:
                    # Strict matched ablation: use the no-snow validation-selected
                    # hyperparameters in BOTH feature sets. Snow does not get retuned.
                    _,m,params=next(c for c in candidates if c[2]==shared_params[name])
                fitted[(abl,name)]=(m,cols)
                records.append(dict(split='validation',ablation=abl,model=name,**score(va.target,np.maximum(0,m.predict(va[cols])))))
                print(abl,name,'validated',flush=True)
        # Freeze all choices before reading test targets for evaluation. No refit or test tuning.
        (RES/'validation_search.json').write_text(json.dumps(decisions,indent=2))
        (RES/'frozen_parameters.json').write_text(json.dumps(shared_params,indent=2))
        for (abl,name),(m,cols) in fitted.items():
            te.loc[:,abl+'__'+name]=np.maximum(0,m.predict(te[cols]))
            records.append(dict(split='test',ablation=abl,model=name,**score(te.target,te[abl+'__'+name])))
    for part in [va,te]:records.append(dict(split=part.split.iloc[0],ablation='baseline',model='persistence',**score(part.target,part.q)))
    metrics=pd.DataFrame(records);metrics.to_csv(RES/'metrics.csv',index=False)
    predcols=[c for c in te if '__' in c]
    te[['basin','date','target','q']+predcols].to_csv(RES/'test_predictions.csv.gz',index=False)
    groups=[]
    for gid,g in te.groupby('basin'):
        for c in ['q']+predcols:groups.append(dict(basin=gid,model=c,**score(g.target,g[c])))
    pd.DataFrame(groups).to_csv(RES/'basin_metrics.csv',index=False)
    strata=[]
    for label,mask in [('Apr-Jul',te.date.dt.month.between(4,7)),('other_months',~te.date.dt.month.between(4,7))]:
        for c in ['q']+predcols:strata.append(dict(stratum=label,n=int(mask.sum()),model=c,**score(te.loc[mask,'target'],te.loc[mask,c])))
    # Low-flow threshold fixed separately by basin on training targets only.
    low=te.target<te.basin.map(tr.groupby('basin').target.quantile(.1))
    for c in ['q']+predcols:strata.append(dict(stratum='below_training_basin_10th_percentile',n=int(low.sum()),model=c,**score(te.loc[low,'target'],te.loc[low,c])))
    pd.DataFrame(strata).to_csv(RES/'stratified_metrics.csv',index=False)
    # EDA plots use training data only, preserving test isolation during design.
    fig,axs=plt.subplots(1,2,figsize=(10,4))
    for gid,g in tr.groupby('basin'):
        axs[0].plot(g.groupby(g.date.dt.month).q.mean(),label=gid)
        axs[1].plot(g.groupby(g.date.dt.month).snow_storage.mean(),label=gid)
    axs[0].set(title='Training seasonal streamflow',xlabel='Month',ylabel='mm/day')
    axs[1].set(title='Training snow storage'+(' (SWE)' if valid else ' (proxy)'),xlabel='Month',ylabel='mm');axs[1].legend(fontsize=7)
    fig.tight_layout();fig.savefig(RES/'seasonality.png',dpi=170);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,5));im=ax.imshow(tr[base[:18]+snow+['target']].corr(),vmin=-1,vmax=1,cmap='RdBu_r');labels=base[:18]+snow+['target'];ax.set_xticks(range(len(labels)),labels,rotation=90,fontsize=6);ax.set_yticks(range(len(labels)),labels,fontsize=6);fig.colorbar(im,ax=ax);fig.tight_layout();fig.savefig(RES/'correlations.png',dpi=170);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4));m=metrics[metrics.split=='test'].copy();m['label']=m.model+' / '+m.ablation;ax.barh(m.label,m.RMSE);ax.set(xlabel='RMSE (mm/day)',title='Held-out chronological test: 2005-2014');fig.tight_layout();fig.savefig(RES/'comparison.png',dpi=170);plt.close(fig)
    winner=metrics[(metrics.split=='validation')&(metrics.model!='persistence')].sort_values('RMSE').iloc[0];key=winner.ablation+'__'+winner.model
    g=te[(te.basin==te.basin.iloc[0])&(te.date.dt.year==2008)]
    fig,ax=plt.subplots(figsize=(10,3));ax.plot(g.date,g.target,label='Observed next-7-day mean');ax.plot(g.date,g[key],label='Validation-selected model');ax.plot(g.date,g.q,label='Persistence',alpha=.6);ax.legend(fontsize=8);ax.set(ylabel='mm/day',title=f'Fixed illustrative year 2008, basin {te.basin.iloc[0]}');fig.tight_layout();fig.savefig(RES/'hydrograph.png',dpi=170);plt.close(fig)
    metadata=dict(n=len(d),base_features=base,snow_features=snow,real_swe=bool(valid),counts=d.split.value_counts().to_dict(),winner=winner.to_dict(),python=platform.python_version(),target='mean Q(t+1),...,Q(t+7); issue after end of day t',seed=42)
    (RES/'run_metadata.json').write_text(json.dumps(metadata,indent=2));print(metrics.to_string(index=False),flush=True)
    return raw,d,metrics
if __name__=='__main__':run()
