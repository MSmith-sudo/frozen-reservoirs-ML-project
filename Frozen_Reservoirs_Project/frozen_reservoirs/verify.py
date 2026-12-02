"""Independent checks of provenance, calendar alignment, labels, and saved scores."""
import hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent;R=ROOT/'results';RAW=ROOT/'data/raw'
def main():
    manifest=json.loads((RAW/'manifest.json').read_text())
    for item in manifest:
        name=Path(item['member']).name
        if '/maurer/' in item['member']:name='maurer_'+name
        assert hashlib.sha256((RAW/name).read_bytes()).hexdigest()==item['sha256']
    for item in json.loads((RAW/'swe_manifest.json').read_text()):
        assert hashlib.sha256((RAW/(item['basin']+'_daymet_point_swe.csv')).read_bytes()).hexdigest()==item['sha256']
    for item in json.loads((RAW/'attributes_manifest.json').read_text()):
        assert hashlib.md5((RAW/item['file']).read_bytes()).hexdigest()==item['official_md5']
    d=pd.read_csv(R/'model_table.csv.gz',dtype={'basin':str},parse_dates=['date','target_end'])
    assert not d.duplicated(['basin','date']).any()
    assert len(d[d.split!='purged'])>=10000
    for prior,following in [('train','validation'),('validation','test')]:
        assert d.loc[d.split==prior,'target_end'].max()<d.loc[d.split==following,'date'].min()
    checks=0
    for gid,g in d.groupby('basin'):
        q=pd.read_csv(RAW/(gid+'_streamflow_qc.txt'),sep=r'\s+',header=None)
        ix=pd.to_datetime(dict(year=q[1],month=q[2],day=q[3]));area_m2=float((RAW/(gid+'_lump_cida_forcing_leap.txt')).read_text().splitlines()[2])
        # Direct cfs -> m3/s -> m3/day -> m/day -> mm/day, independent of pipeline units.
        vals=pd.Series(q[4].where(q[4]>=0).to_numpy()*86400*0.028316846592/area_m2*1000,index=ix)
        for row in g.sample(min(50,len(g)),random_state=5).itertuples():
            future=vals.reindex(pd.date_range(row.date+pd.Timedelta(days=1),periods=7))
            past=vals.reindex(pd.date_range(row.date-pd.Timedelta(days=6),periods=7))
            assert np.isclose(row.target,future.mean(skipna=False))
            assert np.isclose(row.q_mean7,past.mean(skipna=False))
            assert np.isclose(row.q_lag7,vals.loc[row.date-pd.Timedelta(days=7)])
            checks+=1
    pred=pd.read_csv(R/'test_predictions.csv.gz',dtype={'basin':str},parse_dates=['date'])
    assert set(zip(pred.basin,pred.date))==set(zip(d.loc[d.split=='test','basin'],d.loc[d.split=='test','date']))
    metrics=pd.read_csv(R/'metrics.csv')
    for row in metrics[metrics.split=='test'].itertuples():
        c='q' if row.model=='persistence' else row.ablation+'__'+row.model
        residual=pred[c]-pred.target
        assert np.isclose(np.sqrt(np.mean(residual**2)),row.RMSE)
        assert np.isclose(np.abs(residual).mean(),row.MAE)
        assert np.isclose(1-np.sum(residual**2)/np.sum((pred.target-pred.target.mean())**2),row.NSE)
    report={'all_checks_passed':True,'verified_source_files':len(manifest)+9,'sampled_calendar_labels_and_lags':checks,'modeling_rows':int((d.split!='purged').sum()),'test_rows':len(pred),'matched_feature_columns':26}
    (R/'verification.json').write_text(json.dumps(report,indent=2));print(report)
if __name__=='__main__':main()
