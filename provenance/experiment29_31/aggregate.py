"""Bounded-memory scan, can run while verified byte ranges arrive. MD5 checked before saving."""
from run import *
from download import FILES,D as rawdir,size
import io,time
def sources():
    path=R/'discover_results/paired_background_dataset.tsv'
    assert sha(path)==json.loads((F/'prepared.json').read_text())['inputs'][path.relative_to(R).as_posix()]
    df=read(path,usecols='element_id cell_type R_id A_id mut_pos mut_ref mut_base DNA_mean_R DNA_mean_A'.split())
    d=df[df.cell_type=='HEPG2'].copy()
    d['offset']=d.mut_pos-100
    d=d[d.offset.isin((C[:,None,None]+ds[None,:,None]*[-1,1]).ravel())].copy()
    code=dict(zip('ACGT',range(4)))
    d['k']=d.mut_ref.map(code)^d.mut_base.map(code)
    d=pd.concat([d[['element_id','offset','k']].assign(allele=j,Oligo=d[j+'_id'],DNA=d['DNA_mean_'+j]) for j in 'RA'],ignore_index=True)
    assert d.Oligo.is_unique
    return d
def scan(x,d):
    k=x['accession'];raw=rawdir/(k+'.tsv');path=P/(k+'_counts.tsv.gz')
    key=P/(k+'_counts.json')
    version=sha(P/'aggregate.py')
    if key.exists() and path.exists():
        ck=json.loads(key.read_text())
        if ck['code']==version and ck['output']==sha(path):return
    if not raw.exists():raise RuntimeError('Run download.py first')
    n=x['file_size'];chunks=(n+size-1)//size
    hashed=hashlib.md5()
    lookup=pd.Index(d.Oligo)
    counts=np.zeros((len(d)*3,11),np.int64)
    carry=b'';header=None;rows=0;used=0
    with raw.open('rb') as f:
        last=time.time()
        progress=raw.with_suffix('.chunks')
        for first in range(0,chunks,4):
            end=min(first+4,chunks)
            while not (progress.exists() and set(range(first,end))<=set(map(int,progress.read_text().split()))):
                if time.time()-last>360:raise TimeoutError('Missing part '+str(first))
                time.sleep(2)
            last=time.time()
            chunk=f.read(size*(end-first));hashed.update(chunk)
            data=carry+chunk
            if end==chunks:carry=b''
            else:
                i=data.rfind(b'\n')+1
                data,carry=data[:i],data[i:]
            if header is None:
                head,data=data.split(b'\n',1);header=head.decode().strip().split('\t')
                assert header[:2]==['Barcode','Oligo']
                want=['plasmid_r'+str(i) for i in range(1,6)]+[header[7].split('_')[0]+'_r'+str(i) for i in range(1,6)]
                assert set(header[2:])==set(want)
            dat=pd.read_csv(io.BytesIO(data),sep='\t',header=None,names=header,na_filter=False,dtype={j:np.int32 for j in header[2:]})
            rows+=len(dat)
            idx=lookup.get_indexer(dat.Oligo);use=idx>=0
            q=dat.loc[use]
            split=q.Barcode.str[0]
            r=3*idx[use]+np.where(split.isin(['A','C']),0,np.where(split.isin(['G','T']),1,2))
            used+=len(r)
            counts[:,0]+=np.bincount(r,minlength=len(counts))
            for j,col in enumerate(want):
                counts[:,j+1]+=np.bincount(r,weights=q[col].values,minlength=len(counts)).astype(np.int64)
            if first%100==0:print(k,first,'/',chunks,'scanned',rows,'eligible barcodes',used,flush=True)
    assert hashed.hexdigest()==x['md5sum']
    y=counts.reshape(len(d),3,11);dna=y[:,:,1:6].sum(1).mean(1)
    info=dict(code=version,raw_md5=hashed.hexdigest(),rows=rows,used=used,ids=len(d),miss=int((y[:,:,0].sum(1)==0).sum()),
        split_missing=int((y[:,:2,0]==0).any(1).sum()),other=int(y[:,2,0].sum()),dna_match=float(np.isclose(d.DNA,dna).mean()),columns=want)
    res=d.copy()
    for i,label in enumerate(['AC','GT','other']):
        for j,name in enumerate(['barcodes']+['dna'+str(i+1) for i in range(5)]+['rna'+str(i+1) for i in range(5)]):
            res[label+name]=y[:,i,j]
    res.to_csv(path,index=False,sep='\t',compression={'method':'gzip','compresslevel':3})
    info['output']=sha(path)
    key.write_text(json.dumps(info,indent=2))
    print(k,info,flush=True)
def main():
    d=sources()
    for x in FILES:scan(x,d)
if __name__=='__main__':main()
