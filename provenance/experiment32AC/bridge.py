"""32A gate + 32C fixed geometries, one pass over cached count tables."""
from audit import *
from functools import lru_cache
import csv,traceback
Ds=np.arange(1,6)
offset=C[:,None,None]+Ds[None,:,None]*[-1,1]
K=np.arange(1,4)
design=['Full','A','B','C']
modes=['published','cross','barcode_cross']
def fraction(x):return x*100
def matrices(q):
    global e,ids,n,flags,obs,rep,ix,first,slotkey
    e=read(F/'elements.tsv');ids=e.element_id.tolist();n=len(e)
    assert n==113
    v=read(F/'coverage.tsv').set_index(['element_id','offset']).loc[pd.MultiIndex.from_product([ids,C])]
    assert (v.fold.values.reshape(n,7)==e.fold.values[:,None]).all()
    flags=v.eligible.values.reshape(n,7)
    first=flags.all(1)
    rep=read(H/'replication_elements.tsv')
    for label,df in rep.groupby('kind'):
        assert df.element_id.tolist()==ids and np.array_equal(df.fold,e.fold) and np.array_equal(df.complete6,first)
    ix=pd.MultiIndex.from_product([ids,cells,offset.ravel(),K])
    obs=q.set_index(['element_id','cell_type','offset','k']).reindex(ix)
    G=obs.G.values.reshape(n,2,7,5,2,3)
    complete=np.isfinite(G).all((1,3,4,5))
    assert np.array_equal(complete,v.complete.values.reshape(n,7))
    assert first.sum()==111 and flags[:,:3].all()
    slotkey=pd.MultiIndex.from_product([ids,offset.ravel(),K,['R','A']])
    return G[:,:,:,:,1]-G[:,:,:,:,0]
def count_data():
    arrays=[]
    ref=obs[['R_id','A_id']].values.reshape(n,2,-1)
    for j,acc in enumerate(['ENCFF526SMM','ENCFF769XOF']):
        t=read(H/(acc+'_counts.tsv.gz')).set_index(['element_id','offset','k','allele']).reindex(slotkey)
        a=t.filter(regex='^(AC|GT|other)').values.reshape(n,7,5,2,3,2,3,11)
        good=np.broadcast_to(flags[:,:,None,None,None,None],a.shape[:-2]).ravel()
        assert (t.Oligo.values[good]==ref[:,j].ravel()[good]).all()
        assert np.allclose(a[...,1:6].sum(-2).mean(-1).ravel()[good],t.DNA.values[good])
        arrays.append(a)
    z=np.stack(arrays,1)
    count=z[...,0]
    good=(count[...,:2]>0).all((1,3,4,5,6,7))
    bar=(good|~flags).all(1)
    assert np.array_equal(bar,rep.query("kind=='barcode_cross'").both_barcodes)
    rows=pd.MultiIndex.from_product([ids,cells,C,Ds,[-1,1],K,['R','A']],names=['element_id','cell','center','d','side','k','allele']).to_frame(index=False)
    rows['oligo']=obs[['R_id','A_id']].values.flatten()
    rows[['AC','GT','other']]=count.reshape(-1,3)
    rows['eligible_center']=np.broadcast_to(flags[:,None,:,None,None,None,None],count.shape[:-1]).ravel()
    rows['element_cross']=np.repeat(first,len(rows)//n)
    rows['element_strict']=np.repeat(first&bar,len(rows)//n)
    rows['reason']=np.select([rows.oligo.isna(),~rows.eligible_center,~rows.element_cross,(rows.AC<1)|(rows.GT<1),~rows.element_strict],
        ['missing_pair','incomplete_symmetric_control','incomplete_six','missing_barcode_group','other_slot_barcode_gap'],default='ok')
    rows['A']=rows.center.abs().le(15)
    rows['B']=rows.A & rows.d.ge(2)
    rows['C']=rows.B & rows.k.eq(2)
    save('bridge_coverage',rows)
    y=np.where(flags[:,None,:,None,None,None,None,None,None],z[...,1:],0)
    assert np.isfinite(y).all() and np.array_equal(y[:,0,...,:5],y[:,1,...,:5]) and (bar&first).sum()==102
    def norm(y):
        total=y.sum((0,2,3,4,5,6))
        return y*(total.reshape(2,2,5).mean(2).repeat(5,1)/total)[None,:,None,None,None,None,None,:]
    return [norm(y.sum(-2))[first],norm(y[...,0,:])[first&bar],norm(y[...,1,:])[first&bar]],first&bar
def tv(y,g):
    m=y.reshape(*y.shape[:-1],2,5)[...,g].mean(-1)
    f=np.log2((m[...,1]+.5)/(m[...,0]+.5))
    x=f[...,1]-f[...,0]
    return x[:,:,:,:,1]-x[:,:,:,:,0]
def runs(mode):
    if mode=='published':
        yield 'all',[(T,T)];return
    for g in it.combinations(range(5),2):
        h=sorted(set(range(5))-set(g));g=list(g)
        yield ''.join(str(i+1) for i in g),[(tv(Y[a],g),tv(Y[b],h)) for a,b in ([(0,0)] if mode=='cross' else [(1,2),(2,1)])]
def masks():
    out=[]
    for four in it.combinations(Ds,4):
        a,*rest=four
        for b in rest:
            c,d=[i for i in rest if i!=b]
            for k in it.product(K,repeat=4):
                out.append([a,b,c,d,*k])
    df=pd.DataFrame(out,columns=['d1','d2','d3','d4','k1','k2','k3','k4'])
    df.insert(0,'panel',np.arange(1,len(df)+1))
    df['B']=df.d1.ge(2);df['C']=df.B & df.iloc[:,5:9].eq(2).all(axis=1)
    assert (len(df),df.B.sum(),df.C.sum())==(1215,243,3)
    save('panel_key',df)
    return (df.iloc[:,1:5].values-1)*3+df.iloc[:,5:9].values-1,df.B.values,df.C.values
def sign_panels(t,alt=False):
    y=t.reshape(*t.shape[:-2],15)
    def calc(i,j):
        val=(y[...,idx[:,i]]+y[...,idx[:,j]])*.5
        if alt:return np.where(abs(val)<=1e-12,0,np.sign(val))
        return np.sign(val)
    return calc(0,1),calc(2,3)
def panel_score(pairs,alt=False):
    total=0
    for x,y in pairs:
        u,v=sign_panels(x,alt)
        if x is y:a,b=u,v
        else:a,b=sign_panels(y,alt)
        total+=u*b+v*a
    return 4+2*total/len(pairs)
def center_score(t):
    return np.stack([t.mean(-1),t.mean(-1),t[...,ib].mean(-1),t[...,ic].mean(-1)],-1)*12.5
def collapse(s,mask):
    p=flags[mask].astype(float);p[:,0]=0;p/=p.sum(1,keepdims=True)
    av=np.mean(s[:,:,1:3,:],2)
    av[...,0]=np.nansum(s[:,:,1:,0]*p[:,None,1:],axis=-1)
    return np.stack([s[:,:,0],av,s[:,:,0]-av],-1)
def scalar(q,s):
    # Independent loops across all 15 partitions, 81 substitutions, 2 cells and 7 centers.
    rows=[];chosen=np.flatnonzero(first)[:2];manual=[]
    for i in chosen:
        sub=q[q.element_id==ids[i]]
        for j,cell in enumerate(cells):
            lut={(z.offset,z.k):z for z in sub[sub.cell_type==cell].itertuples()}
            for ci,c in enumerate(C):
                tmp={}
                for d in range(1,6):
                    for k in range(1,4):
                        l,r=[lut[c+x*d,k] for x in [-1,1]]
                        tmp[d,k]=(r.A-r.R)-(l.A-l.R)
                        if j==ci==0 and k==2:
                            for v in [l,r]:
                                manual.append([v.element_id,v.mut_pos,v.mut_ref+'>'+v.mut_base,v.R_id,v.A_id,v.R,v.A,v.A-v.R,tmp[d,k]])
                num=0;den=0
                for a,b in it.combinations(range(1,6),2):
                    for h,k in it.combinations(sorted(set(range(1,6))-{a,b}),2):
                        if a>h:continue
                        for w,x,y,z in it.product([1,2,3],repeat=4):
                            left=tmp[a,w]+tmp[b,x];right=tmp[h,y]+tmp[k,z]
                            num+=1 if left*right>0 else .5 if left*right==0 else 0
                            den+=1
                assert den==1215 and abs(100*num/den-s[i,j,ci])<1e-9
                rows.append([ids[i],cell,c,num,den,100*num/den])
    save('spot_20',pd.DataFrame(manual,columns='element_id pos change R_id A_id R A G T'.split()))
    save('spot_two_elements',pd.DataFrame(rows,columns='element_id cell center same total rate'.split()))
def exact(score):
    # Same directed ref -> alt is equivalent to equal reference within an XOR class.
    z=obs.mut_ref.to_numpy(dtype=object,na_value=np.nan).reshape(n,2,7,5,2,3)
    good=(z[:,:,:,:,0]==z[:,:,:,:,1]).all((1,4))
    count=good.sum(-1)
    complete=flags&(count>=4)
    used=complete.copy()
    for j in [1,3,5]:used[:,j:j+2]=complete[:,j:j+2].all(1)[:,None]
    valid=used[:,0]&used[:,1:].any(1)
    keep=good[:,:,idx//3].all(-1)
    avg=np.where(keep[:,None],score*12.5,0).sum(-1)/np.maximum(keep.sum(-1)[:,None],1)
    avg=avg.mean(1)
    out=[]
    for i,ident in enumerate(ids):
        for j,c in enumerate(C):out.append([ident,c,flags[i,j],count[i,j],keep[i,j].sum() if flags[i,j] else 0,used[i,j],valid[i],avg[i,j] if complete[i,j] else None])
    save('exact_coverage',pd.DataFrame(out,columns='element_id center eligible compatible_d panels exact_center exact_element rate'.split()))
    return dict(eligible_elements=n,eligible_centers=int(flags.sum()),true_4=int(complete[:,0].sum()),true_and_symmetric_pseudo=int(valid.sum()),pairs=int((good&flags[:,:,None]).sum()),possible_pairs=int(flags.sum()*5))
def boot(a,fold=None,seed=42):
    rng=np.random.default_rng(seed);m=len(a)
    if fold is None:vals=rng.choice(a,(10000,m)).mean(1)
    else:
        vals=np.zeros(10000)
        for k in range(5):
            x=a[fold==k]
            if len(x):vals+=rng.multinomial(len(x),np.full(len(x),1/len(x)),10000)@x
        vals/=m
    return np.quantile(vals,[.025,.975,1/120,119/120])
def gate(q):
    global T,Y,idx,ib,ic,cohorts
    T=matrices(q);Y,strict=count_data()
    idx,ib,ic=masks()
    cohorts=dict(published=np.ones(n,bool),cross=first,barcode_cross=strict)
    hist=read(F/'primary.tsv');hist=hist[hist.cell=='both']
    control=read(H/'replication.tsv')
    original=read(F/'windows.tsv').set_index(['element_id','cell','offset']).reindex(pd.MultiIndex.from_product([ids,cells,C]))
    audit=[];mets=[];saved={}
    for mode,goal in zip(modes,[8.41,8.16,6.70]):
        mask=cohorts[mode]
        stacks=[]
        for split,pairs in runs(mode):
            panels=panel_score(pairs)
            s=panels.mean(-1)*12.5
            if mode=='published':
                scalar(q,s)
                dump(P/'exact_summary.json',exact(panels))
                orig=original.rate.values.reshape(s.shape)
                assert np.nanmax(abs(s-orig))<1e-8
            stacks.append(panels)
        # Store one copy of all panel scores for the bridge; 255 marks missing slots.
        saved[mode]=np.nan_to_num(np.array(stacks),nan=255).astype(np.uint8)
        ss=saved[mode].mean(0).mean(-1)*12.5
        s=collapse(np.repeat(ss[...,None],4,-1),mask)[:,:,0]
        vals=s.mean(1)[:,2]
        histval=e.E20.values if mode=='published' else rep[rep.kind==mode].gap.values[mask]
        err=np.max(abs(vals-histval))
        assert err<1e-8 and round(vals.mean(),2)==goal,(mode,err,vals.mean())
        if mode!='published':
            base=rep[rep.kind==mode].loc[mask,['true_H','pseudo_H','true_K','pseudo_K']].values
            assert np.max(abs(s[:,:,:2].reshape(len(s),4)-base))<1e-8
            old=control[(control['sample']=='six')&(control.cell=='both')&(control.kind==mode)].iloc[0]
            orig=boot(vals,e.fold.values[mask],2932)
            assert np.allclose(orig[:2],[old.lo,old.hi],atol=1e-7)
            audit.append([mode,len(vals),goal,vals.mean(),err,*orig[:2],*boot(vals,e.fold.values[mask])[:2],None,None])
        for i,(ident,z) in enumerate(zip(e.element_id[mask],s)):
            mets.append([mode,ident,*z[0,:2],*z[1,:2],vals[i],histval[i]])
    for a in hist.itertuples():
        z=e['E'+str(a.test)].dropna().values
        ref=boot(z,seed=1922)
        assert np.allclose(ref,[a.lo,a.hi,a.adjlo,a.adjhi],atol=1e-8) and abs(z.mean()-a.mean)<1e-9
        audit.append(['E'+str(a.test),len(z),a.mean,z.mean(),np.max(abs(e.E20.values-np.array([r[-2] for r in mets[:n]]))) if a.test==20 else None,*ref[:2],*boot(z)])
    save('reproduction_audit',pd.DataFrame(audit,columns='test n reference value max_element_error old_lo old_hi seed42_lo seed42_hi seed42_adjlo seed42_adjhi'.split()))
    save('panel_metrics',pd.DataFrame(mets,columns='mode element_id true_H pseudo_H true_K pseudo_K delta historical'.split()))
    np.savez_compressed(P/'gate_cache.npz',**saved,T=T,**{'Y'+str(j):a for j,a in enumerate(Y)})
    dump(P/'gate_pass.json',dict(cache=sha(P/'gate_cache.npz'),audit=sha(P/'audit.py'),bridge=sha(P/'bridge.py'),inputs=sha(P/'input_sha256.json')))
    print('32A PASS',js(P/'exact_summary.json'))
if __name__=='__main__':
    try:gate(prepare())
    except Exception:
        (P/'audit_exception.log').write_text(traceback.format_exc(),encoding='utf8');raise
