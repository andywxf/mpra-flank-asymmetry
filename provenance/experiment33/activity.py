"""Compare de novo common activity scores with the archived per-element G scores."""
from run import *
from analysis33 import load
def analyze_activity():
    import run as m
    B=R/'experiment32AC'
    rec=js(B/'final_manifest.json')['files']
    for k in ['gate_cache.npz','panel_metrics.tsv','local_pairs.tsv.gz']:
        assert digest(B/k)==rec[k]
    z=np.load(B/'gate_cache.npz')
    old=pd.read_csv(B/'panel_metrics.tsv',sep='\t')
    q=read(B/'local_pairs.tsv.gz','element_id cell_type offset k A R fold_id')
    assert np.array_equal(q.element_id.map(m.folds.fold).dropna().values,q[q.element_id.isin(m.inc)].fold_id.values)
    side=np.arange(1,6)[:,None]*[-1,1]
    ix=pd.MultiIndex.from_product([m.inc,cells,(np.array(C)[:,None,None]+side).ravel(),[1,2,3]])
    q=q.set_index(['element_id','cell_type','offset','k']).reindex(ix)
    Hval=((q.A+q.R)/2).values.reshape(113,2,7,5,2,3)
    ci=pd.MultiIndex.from_product([m.inc,C])
    flags=m.cover.set_index(['element_id','offset']).loc[ci].eligible.values.reshape(113,7)
    pairs,dis=plan(5)
    def signals(t):
        x=t[...,pairs[:,0],:,None]+t[...,pairs[:,1],None,:]
        return np.sign(x).mean((-1,-2))
    def cmp(x,y):
        return 50+25*((x[...,dis[:,0]]*y[...,dis[:,1]]+y[...,dis[:,0]]*x[...,dis[:,1]]).mean(-1))
    def signal(y,g):
        w=y.reshape(*y.shape[:-1],2,5)[...,g].mean(-1)
        a=np.log2((w[...,1]+.5)/(w[...,0]+.5)).mean(-1)
        return signals(a[:,:,:,:,1]-a[:,:,:,:,0])
    Y=[z['Y'+str(i)] for i in range(3)]
    ref=read(R/'experiment29_31/replication_elements.tsv').query("kind=='barcode_cross'")
    assert ref.element_id.to_list()==m.inc
    strict=ref.complete6&ref.both_barcodes
    rows=[];results=[]
    for mode,mask in [('published',np.ones(113,bool)),('cross',flags.all(1)),('barcode_cross',strict.values)]:
        a=old[old['mode']==mode];ids=a.element_id.to_list()
        assert ids==list(np.array(m.inc)[mask])
        if mode=='published':
            s=signals(Hval[:,:,:,:,1]-Hval[:,:,:,:,0])
            rates=cmp(s,s)
            assert np.isfinite(rates.transpose(0,2,1)[flags]).all()
        else:
            sub=[]
            for g in it.combinations(range(5),2):
                h=sorted(set(range(5))-set(g))
                for j,k in ([(0,0)] if mode=='cross' else [(1,2),(2,1)]):
                    sub.append(cmp(signal(Y[j],list(g)),signal(Y[k],h)))
            rates=np.mean(sub,axis=0)
            assert np.isfinite(rates).all()
        true=rates[:,:,0];ps=np.where(flags[mask,None,1:],rates[:,:,1:],0).sum(2)/flags[mask,1:].sum(1)[:,None]
        gt=a[['true_H','true_K']].values;gp=a[['pseudo_H','pseudo_K']].values
        assert np.allclose((gt-gp).mean(1),a.delta,atol=1e-8,rtol=0)
        mtx=np.stack([gt,gp,gt-gp,true,ps,true-ps,gt-gp-(true-ps)],-1)
        names=['G_anchor','G_control','G_gap','H_anchor','H_control','H_gap','G_minus_H']
        for j,name in enumerate(['both']+cells):
            t=mtx.mean(1) if j==0 else mtx[:,j-1]
            for e,v in zip(ids,t):rows.append([mode,e,name,*v])
            for k,label in enumerate(names):
                rng=np.random.default_rng(42)
                if mode=='published':d=rng.choice(t[:,k],(10000,len(t))).mean(1)
                else:
                    d=np.zeros(10000)
                    for h in range(5):
                        x=t[m.folds.loc[ids].fold.values==h,k]
                        d+=rng.multinomial(len(x),np.full(len(x),1/len(x)),10000)@x/len(t)
                results.append([mode,name,label,len(t),t[:,k].mean(),*np.quantile(d,[.025,.975]),np.median(t[:,k]),sum(t[:,k]>1e-8)])
    tab=pd.DataFrame(rows,columns=['mode','parent','cell',*names])
    save('activity_elements',tab)
    df=pd.DataFrame(results,columns='mode cell metric n mean lo hi median positive'.split())
    save('activity_comparison',df)
    save('activity_common102',tab[(tab.cell=='both')&tab.parent.isin(ids)].groupby('mode')[names].mean().reset_index())
    print(df[(df.cell=='both')&df.metric.isin(names[2::3]+['G_minus_H'])].round(2).to_string(index=False))
if __name__=='__main__':
    sources();history();analyze_activity()
