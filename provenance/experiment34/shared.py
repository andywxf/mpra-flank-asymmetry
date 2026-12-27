"""Input validation and the unchanged 30/32C panel definitions."""
import os
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:os.environ[k]='1'
import sys,itertools as it,json,hashlib,time,io
from pathlib import Path
import numpy as np,pandas as pd
from threadpoolctl import threadpool_limits
threadpool_limits(1)
P=Path(__file__).resolve().parent;R=P.parent;H=R/'experiment29_31';B=R/'experiment32AC';S=R/'experiment33'
def js(x):return json.loads(x.read_text(encoding='utf8'))
def dump(name,x):(P/name).write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf8')
def sha(x):
    with x.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(k,t):
    if isinstance(t,list):t=pd.DataFrame(t)
    t.to_csv(P/(k+'.tsv'),sep='\t',index=False,float_format='%.11g')
def tab(x):return pd.read_csv(x,sep='\t')
known={H/k:v for k,v in js(H/'manifest.json').items()}
known.update({S/k:v for k,v in js(S/'manifest.json')['files'].items()})
known.update({B/k:v for k,v in js(B/'final_manifest.json')['files'].items()})
known.update({R/k:v for k,v in js(H/'freeze.json')['files'].items()})
known.update({R/k:v for k,v in js(R/'experiment19_22/manifest.json')['files'].items()})
def checked(x):
    assert x in known and sha(x)==known[x],str(x)
    return x
cells=['HEPG2','K562'];centers=[0,-15,15,-30,30,-45,45];offset=np.array(centers)[:,None,None]+np.arange(1,6)[None,:,None]*[-1,1]
splits=[(list(i),sorted(set(range(5))-set(i))) for i in it.combinations(range(5),2)]
pair=np.array(list(it.combinations(range(5),2)))
i1,i2=np.array([(i,j) for i,j in it.combinations(range(10),2) if not set(pair[i])&set(pair[j])]).T
names=['cross','strict'];files=['ENCFF526SMM','ENCFF769XOF']
def info():
    a=tab(checked(H/'replication_elements.tsv')).query("kind=='barcode_cross'").reset_index(drop=True)
    z=tab(checked(R/'experiment19_22/elements.tsv'))
    assert len(z)==113 and a.element_id.equals(z.element_id) and a.fold.equals(z.fold)
    t=a[a.complete6].reset_index(drop=True)
    assert len(t)==111 and t.both_barcodes.sum()==102 and len(i1)==15
    return a,t
def norm(x):
    tot=x.sum((0,2,3,4,5,6))
    f=tot.reshape(2,2,5).mean(2).repeat(5,1)/tot
    return x*f[None,:,None,None,None,None,None,:],f
def activity(x,g):
    a=x.reshape(*x.shape[:-1],2,5)[...,g].mean(-1)
    return np.log2((a[...,1]+.5)/(a[...,0]+.5))
def statsT(x,g):
    a=activity(x,g)
    t=a[:,:,:,:,1]-a[:,:,:,:,0]
    # avoid rounding-induced sign changes versus the published subtraction order
    val=a[...,1]-a[...,0];h=a.mean(-1)
    return np.stack([val[:,:,:,:,1]-val[:,:,:,:,0],h[:,:,:,:,1]-h[:,:,:,:,0]],-1)
def parts(arr):
    # output n x cell x center x split x group x distance x class x feature
    return np.stack([np.stack([statsT(arr[j],g),statsT(arr[len(arr)-1-j],h)],axis=3) for g,h in splits for j in range(len(arr))],axis=3)
def panels(t):
    return np.sign(t[...,pair[:,0],:,None]+t[...,pair[:,1],None,:]).mean((-1,-2))
def compare(x,y):return .5+.25*(x[...,i1]*y[...,i2]+x[...,i2]*y[...,i1]).mean(-1)
def score(t):
    s=panels(t)
    return compare(s[...,0,:],s[...,1,:]).mean(-1)
def sig(t):
    # per-panel averaged 0/1 rates, all classes. Track actual tie frequency separately for Brier.
    x=t[...,pair[:,0],:,None]+t[...,pair[:,1],None,:]
    z=np.sign(x).mean((-1,-2));a=(x!=0).mean((-1,-2))
    p=compare(z[...,0,:],z[...,1,:]).mean(-1)
    nt=(2*compare(a[...,0,:],a[...,1,:])-1).mean(-1)
    return p,1-nt
def types(p):return np.stack([p[:,:,0],p[:,:,1:].mean(2)],2)
def delta(p):
    z=types(p).mean(1)
    return (z[:,0]-z[:,1])*100
def weights(fold,n=10000,seed=42):
    rng=np.random.default_rng(seed)
    w=np.ones((n+1,len(fold)))
    for f in range(5):
        j=np.where(fold==f)[0];k=len(j)
        if k:w[1:,j]=rng.multinomial(k,np.ones(k)/k,n)
    return w
def summarize(x,fold,n=10000):
    q=weights(np.array(fold),n)@x/len(x)
    l,h=np.quantile(q[1:],[.025,.975])
    return dict(n=len(x),mean=q[0],lo=l,hi=h)
def write_cache():
    a,d=info();sel=d.both_barcodes.values
    ref=tab(checked(S/'activity_elements.tsv')).query("cell=='both'")
    with np.load(checked(B/'gate_cache.npz')) as data:
        for i,mode in enumerate(names):
            el=d if i==0 else d[sel]
            t=parts([data['Y0']] if i==0 else [data['Y1'],data['Y2']])
            q=ref[ref['mode']==['cross','barcode_cross'][i]].set_index('parent').loc[el.element_id]
            for j,name in enumerate(['G','H']):
                p=score(t[...,j])
                assert np.allclose(types(p).mean(1)*100,q[[name+'_anchor',name+'_control']],atol=1e-8,rtol=0)
            np.save(P/(mode+'.npy'),t)
    dump('t_cache.json',{m:sha(P/(m+'.npy')) for m in names})
def load(mode):
    p=P/(mode+'.npy')
    assert sha(p)==js(P/'t_cache.json')[mode]
    return np.load(p,mmap_mode='r')
def raw(hashseed=None):
    a,d=info();ids=a.element_id
    ix=pd.MultiIndex.from_product([ids,offset.ravel(),[1,2,3],['R','A']])
    out=[];ol=None
    for f in files:
        tab0=tab(checked(H/(f+'_counts.tsv.gz'))).set_index(['element_id','offset','k','allele'])
        if hashseed is None:
            q=tab0.reindex(ix);x=q.filter(regex='^(AC|GT|other)').values
            if ol is None:ol=q.Oligo.fillna('').values
            else:assert np.array_equal(ol,q.Oligo.fillna('').values)
            j=3
        else:
            meta=js(P/(f+'_hash.json'));path=P/(f+'_hash.npz')
            assert meta['npz']==sha(path) and meta['old']==known[H/(f+'_counts.tsv.gz')] and meta['raw']==js(H/(f+'_counts.json'))['raw_md5']
            b=np.load(path)['counts'][meta['seeds'].index(hashseed)]
            ind=tab0.index.get_indexer(ix);x=b[ind].astype(float);x[ind<0]=0;j=2
        out.append(x.reshape(113,7,5,2,3,2,j,11))
    flags=tab(checked(R/'experiment19_22/coverage.tsv')).set_index(['element_id','offset']).loc[pd.MultiIndex.from_product([ids,centers])].eligible.values.reshape(113,7)
    assert np.array_equal(flags.all(1),a.complete6)
    y=np.where(flags[:,None,:,None,None,None,None,None,None],np.stack(out,axis=1),0)
    assert np.isfinite(y).all() and np.array_equal(y[:,0,...,0:6],y[:,1,...,0:6])
    return y.astype('int64'),flags,ol
