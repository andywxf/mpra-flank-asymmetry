"""Additional same-coordinate controls and independent arithmetic checks."""
from run import *
from analysis33 import load
def combos(r):
    if r==3:
        return np.array([(a*3+i,b*3+j) for a,b in it.combinations(range(3),2) for i,j in it.product(range(3),repeat=2)])
    return np.array([[3*d+c for d,c in zip((a,b,*sorted(set(f)-{a,b})),k)] for f in it.combinations(range(r),4) for a in [f[0]] for b in f[1:] for k in it.product(range(3),repeat=4)])
def simple(x):
    # unweighted one distance on each side of the comparison
    u=np.sign(x).mean(1);i,j=np.array(list(it.combinations(range(5),2))).T
    return 50+50*(u[i]*u[j]).mean(0)
def supplement():
    import run as m
    v=load('position_support').query("control=='mirror100' and status=='ok'").reset_index(drop=True)
    assert len(v)==14 and v.parent.nunique()==11
    mid=load('spatial_profile').set_index(['parent','anchor','center'])
    w=load('window_audit')
    assert not (w.included&(w.reason!='ok')).any()
    assert np.all(w.loc[w.included&w.other.notna()].eval('abs(center-other)>radius'))
    assert np.all(w.loc[w.included&(w.offset!=0)].eval('abs(offset)>radius'))
    # Direct four-allele reconstruction in the small cached table only, alternate pivot ordering.
    raw=read(F/'dual_cache.tsv.gz')
    signals={};qa=[];mm={r:combos(r) for r in radii}
    for e,frame in raw.groupby('sat_ref_parent'):
        if e not in set(v.parent):continue
        aa=sorted(vv for vv in m.dual[m.dual.parent==e].anchor)
        wide=frame.pivot(index=['mut_pos','mut_base'],columns=['cell_type','allele'],values='log2FC').reindex(columns=pd.MultiIndex.from_product([cells,['RR','AR','RA','AA']])).dropna()
        arr=np.full((201,3,2,4),np.nan)
        for pos,df in wide.groupby(level=0):
            if len(df)!=3 or pos in aa:continue
            keys=df.index.get_level_values(1)
            ref,=set('ACGT')-set(keys)
            for k,alt in enumerate(keys):
                arr[int(pos),('ACGT'.index(alt)^'ACGT'.index(ref))-1]=df.values[k].reshape(2,4)
        for ix,a in enumerate(aa):
            u=arr[...,[0,2] if ix==0 else [0,1]]
            y=arr[...,[1,3] if ix==0 else [2,3]]
            def val(arr,c,r):
                d=np.arange(1,r+1)
                t=arr[c+d]-arr[c-d]
                assert np.isfinite(t).all()
                scores=t.reshape(r*3,2,2)[mm[r]]
                g,h=np.split(scores,2,1)
                z=50+50*(np.sign(g.mean(1))*np.sign(h.mean(1))).mean(0)
                return z.mean(-1),t
            # One representative window per available radius per dual anchor
            for row in w[(w.parent==e)&(w.anchor==a)&w.included&(w.offset==0)].itertuples():
                z,_=val(y-u,a,row.radius)
                err=max(abs(z[0]-row.HepG2),abs(z[1]-row.K562))
                qa.append([e,a,row.radius,len(mm[row.radius]),err])
                assert err<1e-8
            if not ((v.parent==e)&(v.anchor==a)).any():continue
            for c in (a,200-a):
                z,t=val(y-u,c,5);zH,_=val((y+u)*.5,c,5)
                ref=mid.loc[e,a,c]
                assert abs(z.mean()-ref.rate)<1e-8
                signals[e,a,c]=np.r_[z,simple(t).mean(),zH.mean(),ref.gc,ref.loghits,ref.depth]
    save('enumeration_check',pd.DataFrame(qa,columns=['parent','anchor','radius','panels','error_pp']))
    rows=[]
    for r in v.itertuples():
        x=signals[r.parent,r.anchor,r.anchor];y=signals[r.parent,r.anchor,r.center]
        dif=x-y
        assert abs(dif[:2].mean()-r.delta)<1e-8
        rows.append([r.parent,r.anchor,r.center,r.true,r.pseudo,r.delta,*dif[:3],x[3],y[3],dif[3],r.delta-dif[3],*dif[4:],bool((abs(dif[4:])<=[.1,.7,.5]).all())])
    cols='parent anchor center true pseudo delta HepG2 K562 onepair H_true H_pseudo H_gap G_minus_H gc_difference loghit_difference depth_difference within_calipers'.split()
    frame=pd.DataFrame(rows,columns=cols)
    save('mirror_supplement',frame)
    a=frame.groupby('parent')[cols[3:-1]].mean()
    loo=a.copy();loo['mean_without_parent']=(a.delta.sum()-a.delta)/(len(a)-1)
    save('mirror_parents',loo.reset_index())
    summaries=[summarize(k,a[k]) for k in cols[3:13]]
    # identical offsets in single-anchor fragments; reuse rates if a profiled position exists
    centers=sorted(set(v.anchor)|set(v.center))
    x=read(F/'activities.tsv.gz','element_id cell_type offset k A R')
    ix=pd.MultiIndex.from_product([m.inc,cells,np.arange(-99,101),[1,2,3]])
    x=x.set_index(['element_id','cell_type','offset','k']).reindex(ix)
    mat=(x.A-x.R).values.reshape(len(m.inc),2,200,3)
    assert all(abs(c-100)>5 for c in centers)
    vals={}
    for c in centers:
        d=np.arange(1,6)
        known=mid[(mid.panel=='single')&(mid.reason=='ok')].reset_index().query("center==@c").set_index('parent').rate
        z=known.reindex(m.inc).to_numpy(copy=True)
        miss=np.isnan(z)
        if miss.any():
            u=(mat[miss][:,:,c-1+d]-mat[miss][:,:,c-1-d]).transpose(2,3,0,1)
            z[miss]=agreement(u,5).mean(1)
        vals[c]=z
    mat=np.array([np.mean([vals[r.anchor]-vals[r.center] for r in g.itertuples()],axis=0) for _,g in v.groupby('parent')])
    good=np.isfinite(mat).all(0)
    save('coordinate_controls',pd.DataFrame(mat.T,index=m.inc,columns=a.index).rename_axis('single_parent').reset_index())
    mat=mat[:,good]
    rng=np.random.default_rng(42)
    def weights(n):return rng.multinomial(n,np.ones(n)/n,10000)/n
    U=weights(len(a));V=weights(mat.shape[1])
    ctrl=((U@mat)*V).sum(1)
    adjusted=U@a.delta.values-ctrl
    for key,mean,b in [('same_positions_single',mat.mean(),ctrl),('mirror_minus_single',a.delta.mean()-mat.mean(),adjusted)]:
        lo,hi=np.quantile(b,[.025,.975])
        summaries.append(dict(test=key,n=len(a),singles=mat.shape[1],mean=mean,lo=lo,hi=hi))
    save('supplement_summary',summaries)
    print(pd.DataFrame(summaries)[['test','mean','lo','hi','positive']].round(2).to_string(index=False))
    print('single controls, caliper count, leave one out, arithmetic error',mat.shape,frame.within_calipers.sum(),loo.mean_without_parent.agg(['min','max']).round(2).values,max(r[-1] for r in qa))
if __name__=='__main__':
    sources();history();supplement()
