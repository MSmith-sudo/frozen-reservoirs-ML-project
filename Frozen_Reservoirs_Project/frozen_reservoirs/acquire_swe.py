"""Official ORNL Daymet V4 single-grid-cell SWE at CAMELS gauge coordinates.
This is a point snow indicator, NOT basin-average SWE. No spatial aggregation claim.
"""
from pathlib import Path
import csv,json,hashlib,urllib.parse,subprocess,sys
from acquire import DATA,get
def main():
    ids=json.loads((DATA/'selected.json').read_text())
    topo={r['gauge_id']:r for r in csv.DictReader((DATA/'camels_topo.txt').open(),delimiter=';')}
    manifest=[]
    for gid in ids:
        r=topo[gid];params={'lat':r['gauge_lat'],'lon':r['gauge_lon'],'vars':'swe','start':'1980-01-01','end':'2014-12-31'}
        url='https://daymet.ornl.gov/single-pixel/api/data?'+urllib.parse.urlencode(params)
        p=DATA/(gid+'_daymet_point_swe.csv')
        if not p.exists():
            if sys.platform=='win32':
                # Windows certificate store supports managed enterprise certificates.
                subprocess.run(['powershell','-NoProfile','-Command',"Invoke-WebRequest -Uri '"+url+"' -OutFile '"+str(p)+"'"],check=True)
            else:p.write_bytes(get(url)[0])
        manifest.append({'basin':gid,'url':url,'latitude':params['lat'],'longitude':params['lon'],'representation':'nearest Daymet 1-km grid cell to gauge; not basin mean','sha256':hashlib.sha256(p.read_bytes()).hexdigest()})
        print(gid,p.stat().st_size,p.read_text().splitlines()[:9],flush=True)
    (DATA/'swe_manifest.json').write_text(json.dumps(manifest,indent=2))
if __name__=='__main__':main()
