"""Retrieve exact members of the official CAMELS ZIP using HTTP byte ranges."""
import io, json, struct, urllib.request, zipfile, hashlib, time, csv
from pathlib import Path
ROOT=Path(__file__).resolve().parent
DATA=ROOT/'data/raw'
BASE='https://zenodo.org/records/15529996/files/'
URL=BASE+'basin_timeseries_v1p2_metForcing_obsFlow.zip'
def audit_attributes():
    expected={'camels_clim.txt':'67f22592f3fb72c57df81358ce68458b','camels_topo.txt':'0f6267838c40b1507b64582433bc0b8e','camels_name.txt':'c96491b32c4df55a31bead7ceca7d64b'}
    manifest=[]
    for name,md5 in expected.items():
        b=(DATA/name).read_bytes();assert hashlib.md5(b).hexdigest()==md5,'Official attribute checksum mismatch'
        manifest.append({'file':name,'url':BASE+name,'official_md5':md5,'sha256':hashlib.sha256(b).hexdigest()})
    (DATA/'attributes_manifest.json').write_text(json.dumps(manifest,indent=2))
def get(url, span=None):
    for attempt in range(5):
        try:
            req=urllib.request.Request(url,headers={'Range':f'bytes={span}'} if span else {})
            with urllib.request.urlopen(req,timeout=120) as r:
                if span and r.status!=206: raise RuntimeError('Server must support HTTP ranges')
                return r.read(),{k.lower():v for k,v in r.headers.items()}
        except Exception:
            if attempt==4: raise
            time.sleep(2**attempt)
class RemoteZip(io.RawIOBase):
    def __init__(self):
        self.tail,h=get(URL,'-65536'); self.size=int(h['content-range'].split('/')[-1]); self.pos=0
    def seekable(self): return True
    def seek(self,n,whence=0):
        self.pos=n if whence==0 else self.pos+n if whence==1 else self.size+n
        return self.pos
    def tell(self): return self.pos
    def read(self,n=-1):
        n=self.size-self.pos if n<0 else min(n,self.size-self.pos)
        if n<=0:return b''
        if self.pos>=self.size-len(self.tail): b=self.tail[self.pos-(self.size-len(self.tail)):][:n]
        else:b,_=get(URL,f'{self.pos}-{self.pos+n-1}')
        self.pos+=len(b);return b
def main():
    DATA.mkdir(parents=True,exist_ok=True)
    for name in ['camels_clim.txt','camels_topo.txt','camels_name.txt']:
        p=DATA/name
        if not p.exists():p.write_bytes(get(BASE+name)[0])
    audit_attributes()
    # Selection uses only pre-2000 forcing, not full-record climatic attributes or target skill.
    z=zipfile.ZipFile(RemoteZip()); names=z.namelist()
    (DATA/'archive_members.json').write_text(json.dumps(names,indent=2))
    print('Members',len(names),flush=True)
    # Western mountain basins, deterministic ID order; candidates screened by training snow precipitation.
    topo=list(csv.DictReader((DATA/'camels_topo.txt').open(),delimiter=';'))
    candidates=sorted([r for r in topo if float(r['gauge_lon']) < -105 and float(r['elev_mean'])>=1500],key=lambda r:r['gauge_id'])
    manifest=[]; selected=[]
    for row in candidates:
        gid=row['gauge_id']
        matches=[n for n in names if '/daymet/' in n and n.endswith(gid+'_lump_cida_forcing_leap.txt')]
        if not matches:continue
        fn=matches[0]; p=DATA/Path(fn).name
        if not p.exists():p.write_bytes(z.read(fn))
        lines=p.read_text().splitlines();header=lines[3].split();f=[dict(zip(header,map(float,line.split()))) for line in lines[4:] if line.strip()]
        train=[r for r in f if r['Year']<2000]
        frac=sum(r['prcp(mm/day)'] for r in train if (r['tmax(C)']+r['tmin(C)'])/2<0)/sum(r['prcp(mm/day)'] for r in train)
        if frac<0.25:continue
        flow=[n for n in names if n.endswith(gid+'_streamflow_qc.txt')][0]
        q=DATA/Path(flow).name
        if not q.exists():q.write_bytes(z.read(flow))
        qf=[line.split() for line in q.read_text().splitlines() if line.strip()]
        if sum(int(r[1])<2000 and float(r[4])>=0 for r in qf)<6000:continue
        selected.append(gid)
        for member,file in [(fn,p),(flow,q)]:
            manifest.append({'basin':gid,'url':URL,'member':member,'sha256':hashlib.sha256(file.read_bytes()).hexdigest(),'bytes':file.stat().st_size})
        print(gid,'training snow fraction',round(frac,3),'SWE range',min(r['swe(mm)'] for r in f),max(r['swe(mm)'] for r in f),flush=True)
        if len(selected)==6:break
    # Also inspect the official Maurer forcing as an alternative SWE source.
    for gid in selected:
        matches=[n for n in names if '/maurer/' in n and gid in Path(n).name and n.endswith('.txt')]
        if matches:
            fn=matches[0];p=DATA/('maurer_'+Path(fn).name)
            if not p.exists():p.write_bytes(z.read(fn))
            manifest.append({'basin':gid,'url':URL,'member':fn,'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'bytes':p.stat().st_size})
            print('Maurer',gid,p.read_text().splitlines()[3:5],flush=True)
    (DATA/'selected.json').write_text(json.dumps(selected,indent=2))
    (DATA/'manifest.json').write_text(json.dumps(manifest,indent=2))
    assert len(selected)==6,'Insufficient eligible basins'
if __name__=='__main__':main()
