from pathlib import Path
import json, hashlib, itertools, time
import pandas as pd
import numpy as np
OUT=Path(__file__).resolve().parent
ROOT=OUT.parent
OLD=ROOT/'discover_results'
DATA=ROOT/'data_satmut'
PRIOR=ROOT/'results'
PFM=next((ROOT/'JASPAR2022_vertebrates').glob('*jaspar.txt'))
BASE='ACGT'
BINS=[0,5,10,20,40,60,100]
LABELS=['1-5','6-10','11-20','21-40','41-60','61-100']
def save(frame,name):
    frame.to_csv(OUT/name,sep='\t',index=False,float_format='%.12g')
def load():
    x=pd.read_csv(OLD/'paired_background_dataset.tsv',sep='\t')
    f=pd.read_csv(OLD/'group_fold_assignment.tsv',sep='\t')
    x=x.merge(f,on=['pair_id','element_id','cell_type'],validate='1:1')
    assert x.pair_id.is_unique and len(f)==len(x)==136052
    assert x.groupby('element_id').fold_id.nunique().max()==1
    assert x.groupby('group_id').fold_id.nunique().max()==1
    assert x.groupby('element_id').group_id.nunique().max()==1
    assert x.element_id.nunique()==x.group_id.nunique()==114
    assert x.anchor_pos.eq(100).all() and (x.distance.eq((x.mut_pos-100).abs()) & x.distance.gt(0)).all()
    x['bin']=pd.cut(x.distance,BINS,labels=False)
    return x
def verify(x):
    files=[DATA/i for i in json.loads((OLD/'input_hashes.json').read_text(encoding='utf-8-sig'))]
    hashes={str(i.relative_to(ROOT)):hashlib.sha256(i.read_bytes()).hexdigest() for i in files+[PFM,PRIOR/'motif_clusters.tsv',PRIOR/'coordinate_qc.tsv',OLD/'paired_background_dataset.tsv',OLD/'group_fold_assignment.tsv']}
    for k,v in json.loads((OLD/'input_hashes.json').read_text(encoding='utf-8-sig')).items():
        assert hashes[str((DATA/k).relative_to(ROOT))]==v
    (OUT/'inputs.json').write_text(json.dumps(hashes,indent=2))
    a=pd.read_csv(DATA/'satmut.txt.gz',sep='\t',usecols=['ID','cell_type','sat_ref_parent','allele','post_log2Skew','oligomut'])
    s=pd.read_csv(DATA/'satmut_sequences.txt.gz',sep='\t',usecols=['final_id','sequence']).drop_duplicates().set_index('final_id').sequence
    assert s.index.is_unique
    moms=a[a.oligomut.eq('m0') & a.sat_ref_parent.isin(x.element_id)].copy()
    moms['seq']=s.loc[moms.ID].values
    moms=moms.set_index(['sat_ref_parent','cell_type','allele']).seq
    effects=a.set_index(['ID','cell_type'])
    for h in 'RA':
        z=effects.loc[pd.MultiIndex.from_arrays([x[h+'_id'],x.cell_type])].reset_index()
        assert z.allele.eq(h).all() and z.sat_ref_parent.eq(x.element_id).all()
        assert np.allclose(z.post_log2Skew,x['E_'+h])
        assert np.array_equal(moms.loc[pd.MultiIndex.from_arrays([x.element_id,x.cell_type,[h]*len(x)])].values,x['sequence_'+h])
        for seq,j,b,m,r in zip(x['sequence_'+h],x.mut_pos,x.mut_base,s.loc[x[h+'_id']],x.mut_ref):
            assert seq[j-1]==r!=b and seq[:j-1]+b+seq[j:]==m
    assert np.allclose(x.D,x.E_A-x.E_R) and np.allclose(x.abs_D,x.D.abs())
    parents=x.drop_duplicates('element_id').sort_values('element_id')
    assert x.groupby('element_id')[['sequence_R','sequence_A']].nunique().max().max()==1
    qc=pd.read_csv(PRIOR/'coordinate_qc.tsv',sep='\t').set_index('sat_ref_parent').loc[parents.element_id]
    assert qc.window_valid.eq(1).all()
    codes=np.array([[list(r),list(a)] for r,a in zip(parents.sequence_R,parents.sequence_A)],dtype='S1').view('uint8')
    assert codes.shape==(114,2,200) and np.array_equal(np.where(codes[:,0]!=codes[:,1])[1],np.full(114,99))
    # Exhaustive ungapped overlap with both orientations, both backgrounds, no k-mer prefilter.
    best=np.zeros((114,114))
    for other in (codes,codes[:,:,::-1]^np.where((codes[:,:,::-1]==65)|(codes[:,:,::-1]==84),21,4).astype(np.uint8)):
        for shift in range(41):
            n=200-shift
            # Anchor differs at only one site. Exact A/R comparisons for all candidates near 90%.
            u,v=codes[:,0,shift:],other[:,0,:n]
            cnt=(u[:,None,:]==v[None,:,:]).sum(2)
            for i,j in zip(*np.where((cnt>=.9*n-2)&~np.eye(114,dtype=bool))):
                best[i,j]=max(best[i,j],(codes[i,:,None,shift:]==other[j,None,:,:n]).mean(2).max())
    assert best.max()<.9
    for i,j in itertools.combinations(qc.itertuples(),2):
        assert i.chrom!=j.chrom or max(i.window_start_0based,j.window_start_0based)>=min(i.window_end_0based,j.window_end_0based)
    print('All input, sequence and group checks passed',flush=True)

def matrices():
    clusters=pd.read_csv(PRIOR/'motif_clusters.tsv',sep='\t')
    ids=set(clusters.loc[clusters.is_medoid==1,'matrix_id'])
    out={}
    for block in PFM.read_text().split('>')[1:]:
        lines=block.splitlines()
        key=lines[0].split()[0]
        if key not in ids: continue
        assert ''.join(i[0] for i in lines[1:5])==BASE
        a=np.array([np.fromstring(l.split('[')[1].split(']')[0],sep=' ') for l in lines[1:5]]).T+.5
        w=np.log2(4*a/a.sum(1,keepdims=True))
        lo,hi=w.min(1),w.max(1)
        out[key]=(w-lo[:,None])/(hi-lo).sum()
    assert len(out)==287
    return out

def encode(s):
    return np.array([BASE.index(c) for c in s])
def hits(seq,ps):
    res=[]
    for key,w in ps.items():
        length=len(w)
        wins=np.lib.stride_tricks.sliding_window_view(seq,length,axis=1)
        for strand,pwm in enumerate([w,w[::-1,::-1]]):
            score=pwm[np.arange(length),wins].sum(2)
            for k in np.where(score.max(0)>=.85)[0]:
                res.append((key,k,k+length,strand,pwm,*score[:,k]))
    return res
def check_mut(seq,j,b,sel,stat):
    for key,start,end,strand,w,sr,sa in sel:
        u=seq[:,start:end].copy()
        d=w[j-start,b]-w[j-start,u[0,j-start]]
        u[:,j-start]=b
        direct=w[np.arange(end-start),u].sum(1)
        delta=direct-np.array([sr,sa])
        rc=w[::-1,::-1][np.arange(end-start),3-u[:,::-1]].sum(1)
        err=max(abs(delta-d).max(),abs(delta[1]-delta[0]),abs(rc-direct).max())
        stat['max_error']=max(stat['max_error'],float(err))
        stat[['forward','reverse'][strand]]+=1
        if strand:
            old=w[::-1,::-1]
            bad=old[j-start,b]-old[j-start,seq[0,j]]
            stat['old_reverse_discrepancies']+=int(abs(bad-d)>1e-8)
        assert err<1e-8
def local(seq,i,width):
    frag=seq[:,max(0,i-width):i+width+1]
    n=frag.shape[1]
    res=[n,int(n==width*2+1)]
    for r in frag:
        res.append(np.mean((r==1)|(r==2)))
        for k in (2,3):
            z=np.lib.stride_tricks.sliding_window_view(r,k)@(4**np.arange(k)[::-1])
            res.extend(np.bincount(z,minlength=4**k)/len(z))
    return res
def build(x):
    ps=matrices()
    stat=dict(forward=0,reverse=0,max_error=0.,old_reverse_discrepancies=0)
    names=[]
    for pos in ['i','j']:
        for w in [5,10]:
            p=f'{pos}_{w}_'
            names.extend([p+'length',p+'complete'])
            for h in 'RA':
                names.append(p+h+'_gc')
                names.extend(p+h+'_'+''.join(k) for n in (2,3) for k in itertools.product(BASE,repeat=n))
    space=['mut_hit','anchor_hit','joint','clusters_i','clusters_j','clusters_both','local_i_or_j','union_hits','countR','countA','gain','loss']
    cont=['SR','SA','Dref','delta','max_abs_delta','max_abs_Dref','mean_SR','mean_SA','mean_Dref','delta_joint','no_hit']
    subs=['anchor_'+r+b for r in BASE for b in BASE if b!=r]+['mut_'+r+b for r in BASE for b in BASE if b!=r]
    groups={'B1':['cell_K562','distance','signed_distance','log_distance']+LABELS,
            'B2':names+subs,'spatial':space,'scores':cont}
    cols=sum(groups.values(),[])
    assert len(set(cols))==len(cols)
    save(pd.DataFrame([(g,c) for g,l in groups.items() for c in l],columns=['group','name']),'features.tsv')
    arr=np.zeros((len(x),len(cols)),dtype=np.float32)
    arr[:,:4]=np.column_stack([x.cell_type.eq('K562'),x.distance,x.mut_pos-100,np.log1p(x.distance)])
    arr[np.arange(len(x)),4+x.bin]=1
    off=len(groups['B1'])
    for e,df in x.groupby('element_id'):
        row=df.iloc[0]
        seq=np.stack([encode(row.sequence_R),encode(row.sequence_A)])
        allhits=hits(seq,ps)
        def covers(h,j):return h[1]<=j<h[2]
        def count(hs):return len(set(h[0] for h in hs))
        ah=[h for h in allhits if covers(h,99)]
        pref=local(seq,99,5)+local(seq,99,10)
        for pos,f in df.groupby('mut_pos'):
            j=pos-1
            sel=[h for h in allhits if covers(h,j)]
            both=[h for h in sel if covers(h,99)]
            near=[h for h in allhits if any(h[1]<=i+10 and h[2]>i-10 for i in (99,j))]
            nr=sum(h[-2]>=.85 for h in sel)
            na=sum(h[-1]>=.85 for h in sel)
            sp=[bool(sel),bool(ah),bool(both),count(ah),count(sel),count(both),count(near),len(allhits),nr,na,len(sel)-nr,len(sel)-na]
            loc=pref+local(seq,j,5)+local(seq,j,10)
            arr[f.index,off:off+len(loc)]=loc
            for b,idx in f.groupby('mut_base').groups.items():
                assert len(idx)==2
                bi=BASE.index(b)
                check_mut(seq,j,bi,sel,stat)
                def change(h):return h[4][j-h[1],bi]-h[4][j-h[1],seq[0,j]]
                if sel:
                    best=min(sel,key=lambda h:(-max(h[-2:]),h[0],h[1],h[3]))
                    r,a=best[-2:]
                    mr,ma=np.mean([h[-2:] for h in sel],0)
                    con=[r,a,a-r,change(best),max(abs(change(h)) for h in sel),
                         max(abs(h[-1]-h[-2]) for h in sel),mr,ma,ma-mr,
                         max((abs(change(h)) for h in both),default=0),0]
                else: con=[0]*10+[1]
                sub=[0]*24
                sub[subs.index('anchor_'+row.sequence_R[99]+row.sequence_A[99])]=1
                sub[subs.index('mut_'+row.sequence_R[j]+b)]=1
                arr[list(idx),off+len(loc):]=sub+sp+con
    assert np.isfinite(arr).all() and stat['reverse']>0
    stat.update(rows=len(x),groups=114,overlaps=0,similar_pairs=0,matrices=len(ps))
    print(stat,flush=True)
    (OUT/'qc.json').write_text(json.dumps(stat,indent=2))
    np.savez(OUT/'design.npz',X=arr,fold=x.fold_id,group=pd.factorize(x.group_id,sort=True)[0],
             y=x.D,ids=x.pair_id.to_numpy(dtype=str),sizes=[len(g) for g in groups.values()])
if __name__=='__main__':
    x=load()
    verify(x)
    build(x)
