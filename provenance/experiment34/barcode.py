"""One pass on original ENCODE barcodes for the previously unavailable seed splits."""
import io,hashlib,json,sys,time,concurrent.futures as cf,threading
from pathlib import Path
import numpy as np,pandas as pd, requests
P=Path(__file__).resolve().parent;H=P.parent/'experiment29_31'
man=json.loads((H/'manifest.json').read_text(encoding='utf8'))
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def require(k):
    assert man[k]==sha(H/k),k
    return H/k
seeds=[42,43,44];size=8*1024**2;local=threading.local()
def chunk(v,i):
    if not hasattr(local,'s'):local.s=requests.Session()
    n=v['file_size'];lo=i*size;hi=min(n,lo+size)-1
    old=H/'input'/(v['accession']+'.tsv')
    if old.exists() and old.stat().st_size==n:
        with old.open('rb') as f:f.seek(lo);return f.read(hi-lo+1)
    p=P/'blocks'/(v['accession']+'_'+str(i)+'.part')
    if p.exists() and p.stat().st_size==hi-lo+1:return p
    for a in range(9):
        try:
            url='https://encode-public.s3.amazonaws.com/'+v['s3_uri'].split('public/')[1] if a%3!=2 else 'https://www.encodeproject.org'+v['href']
            with local.s.get(url,headers={'Range':f'bytes={lo}-{hi}','Accept-Encoding':'identity'},timeout=(12,65)) as r:
                assert r.status_code==206 and r.headers['Content-Range']==f'bytes {lo}-{hi}/{n}',r.status_code
                assert len(r.content)==hi-lo+1
                p.write_bytes(r.content)
            return p
        except Exception:
            if a==8:raise
            time.sleep(a+1)
def go(v):
    k=v['accession'];out=P/(k+'_hash.npz');meta=out.with_suffix('.json')
    if meta.exists() and out.exists():
        old=json.loads(meta.read_text())
        if old['npz']==sha(out) and old['script']==sha(Path(__file__)) and old['raw']==v['md5sum']:return
    old=pd.read_csv(require(k+'_counts.tsv.gz'),sep='\t')
    lookup=pd.Index(old.Oligo);assert lookup.is_unique
    md=hashlib.md5();tail=b'';nn=(v['file_size']+size-1)//size
    used=rows=0;arr=np.zeros((3,len(old),2,11),np.int64);tot=np.zeros(10,np.int64);zeros=tot.copy()
    (P/'blocks').mkdir(exist_ok=True);st=time.time();paths=[]
    with cf.ThreadPoolExecutor(10) as pool:
        tasks={i:pool.submit(chunk,v,i) for i in range(nn)}
        for i in range(nn):
            part=tasks.pop(i).result()
            if isinstance(part,Path):data=part.read_bytes();paths.append(part)
            else:data=part
            md.update(data);data=tail+data
            if i+1<nn:
                j=data.rfind(b'\n')+1;tail=data[j:];data=data[:j]
            if i==0:
                head,data=data.split(b'\n',1);cols=head.decode().strip().split('\t')
                order=['plasmid_r'+str(z) for z in range(1,6)]+[cols[7].split('_')[0]+'_r'+str(z) for z in range(1,6)]
                assert cols[:2]==['Barcode','Oligo'] and set(cols[2:])==set(order)
            t=pd.read_csv(io.BytesIO(data),sep='\t',header=None,names=cols,na_filter=False,dtype={c:'int32' for c in order})
            ix=lookup.get_indexer(t.Oligo);mask=ix>=0;rows+=len(t);used+=mask.sum()
            X=t[order].values;tot+=X.sum(0);zeros+=(X==0).sum(0)
            b=[u.encode('ascii') for u in t.Barcode.values[mask]]
            X=X[mask];d=ix[mask]*2
            for l,seed in enumerate(seeds):
                prefix=str(seed).encode()+b'|'
                side=np.fromiter((hashlib.sha256(prefix+u).digest()[0]&1 for u in b),dtype=np.int8,count=len(b))
                pos=d+side
                a=arr[l].reshape(-1,11);a[:,0]+=np.bincount(pos,minlength=len(a))
                for r in range(10):a[:,r+1]+=np.bincount(pos,weights=X[:,r],minlength=len(a)).astype('int64')
            if i%75==0:print(k,i,nn,rows,round(time.time()-st,1),flush=True)
    assert md.hexdigest()==v['md5sum'] and rows==53517306 and used==8797962
    ref=old.filter(regex='^(AC|GT|other)').values.reshape(len(old),3,11).sum(1)
    assert np.all(arr.sum(2)==ref[None])
    np.savez_compressed(out,counts=arr)
    meta.write_text(json.dumps(dict(raw=md.hexdigest(),script=sha(Path(__file__)),npz=sha(out),seeds=seeds,rows=rows,used=int(used),order=order,total=tot.tolist(),zeros=zeros.tolist(),old=sha(H/(k+'_counts.tsv.gz'))),indent=2))
    print('VERIFIED',k,flush=True)
    for p in paths:
        if p.resolve().parent==(P/'blocks').resolve() and p.name.startswith(k+'_'):p.unlink()
def main():
    for code in ['ENCSR694VUM','ENCSR909JVP']:
        path=H/(code+'.json')
        assert sha(path)==json.loads((H/'repeat_freeze.json').read_text())[path.name]
        v,=[t for t in json.loads(path.read_text())['files'] if t['file_format']=='tsv' and t['file_size']>10**9]
        go(v)
if __name__=='__main__':main()
