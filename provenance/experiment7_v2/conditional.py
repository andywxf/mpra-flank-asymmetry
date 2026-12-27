from prepare import DATA,OUT,load,save,LABELS
import pandas as pd, numpy as np
from pathlib import Path
E=['element_id','cell_type']
def mothers(x):
    effects=pd.read_csv(DATA/'satmut.txt.gz',sep='\t',usecols=['cell_type','ID','sat_ref_parent','oligomut','allele','log2FC','log2FC_SE'])
    mothers=effects[effects.sat_ref_parent.isin(x.element_id)&effects.oligomut.eq('m0')].rename(columns={'sat_ref_parent':'element_id'})
    t=mothers.pivot(index=E,columns='allele',values=['log2FC','log2FC_SE'])
    m=pd.DataFrame({'m0':t.log2FC.A-t.log2FC.R,'se_m0':np.hypot(t.log2FC_SE.A,t.log2FC_SE.R),
                    'linear_m0':np.exp2(t.log2FC.A)-np.exp2(t.log2FC.R)})
    assert len(m)==228 and np.isfinite(m.values).all()
    raw=effects.set_index(['ID','cell_type']).log2FC
    for h in ['A','R']:
        x[h]=raw.loc[pd.MultiIndex.from_arrays([x[h+'_id'],x.cell_type])].values
    assert x[['A','R']].notna().all().all()
    x['G']=x.A-x.R
    return m
def independent():
    manifest=pd.read_csv(OUT/'external_sources.tsv',sep='\t')
    assert len(manifest)==manifest.member.nunique()==17
    a=pd.read_csv(OUT/'external_matched.tsv',sep='\t')
    assert len(a)==manifest.matched.sum()
    assert (a.window.eq('center') & a.strand.eq('fwd')).all()
    assert (a.SNP+':wC').eq(a.element_id).all()
    assert a.ID.eq(a.SNP+':'+a.allele.map({'ref':'R','alt':'A'})+':wC').all()
    y=a.pivot(index=E+['source'],columns='allele',values=['log2FoldChange','lfcSE'])
    y.columns=['_'.join(k) for k in y.columns]
    y['external']=y.log2FoldChange_alt-y.log2FoldChange_ref
    y['linear_external']=np.exp2(y.log2FoldChange_alt)-np.exp2(y.log2FoldChange_ref)
    y['approx_se']=np.hypot(y.lfcSE_alt,y.lfcSE_ref)
    y['included']=np.isfinite(y.external)
    save(y.reset_index(),'7B_external_pairs.tsv')
    z=y[y.included].groupby(level=E)
    return pd.DataFrame({'external':z.external.mean(),'linear_external':z.linear_external.mean(),'n_sources':z.size(),
                         'se_ext_proxy':z.approx_se.agg(lambda s:np.linalg.norm(s)/len(s))})
def targets(x,seed=42,scale='log2',balanced=False):
    z=x[['element_id','cell_type','fold_id','distance','bin','mut_pos','A','R','G']].copy()
    if scale=='linear':
        z['G']=np.exp2(z.A)-np.exp2(z.R)
    far=z[z.distance>60][['element_id','mut_pos']].drop_duplicates().sort_values(['element_id','mut_pos'])
    far['u']=np.random.default_rng(seed).random(len(far))
    far['i']=far.groupby('element_id').u.rank(method='first')
    z=z.merge(far[['element_id','mut_pos','i']],how='left',on=['element_id','mut_pos'],validate='m:1')
    if balanced:
        z=z[z.groupby(E+['mut_pos']).G.transform('size').eq(3)&z.distance.lt(100)].copy()
        z['side']=np.sign(z.mut_pos-100)
        # Equally weight left and right in each subset, including the held-out control.
        z['zone']=np.select([z.i<=40,z.i>40],[-1,5],default=z.bin)
        z=z.groupby(E+['fold_id','side','zone']).G.mean().groupby(level=[0,1,2,4]).mean().reset_index()
        assert len(z)==228*7
        z['bin']=z.zone
        first=z.zone.eq(-1)
        second=z.zone.eq(5)
    else:
        first=z.i<=40
        second=z.i>40
    B=z[first].groupby(E).G.median().rename('remote')
    C=z[second].groupby(E).G.mean().rename('C')
    t=z[~(first|second)].groupby(E+['fold_id','bin']).G.mean().rename('N').reset_index().join(B,on=E).join(C,on=E)
    t['Y']=t.N-t.C
    assert len(t)==1140 and t.notna().all().all()
    return t
def predict(t,inputs):
    # All fits use other elements only. Refit matched cohorts from scratch.
    out=t.copy()
    out['zero']=0.
    for k in range(5):
        test=t.fold_id==k
        train=t[~test]
        def broadcast(val,cols):
            idx=pd.MultiIndex.from_frame(t.loc[test,cols]) if len(cols)>1 else t.loc[test,cols[0]]
            return val.reindex(idx).values
        out.loc[test,'median']=train.Y.median()
        out.loc[test,'cell_bin']=broadcast(train.groupby(['cell_type','bin']).Y.median(),['cell_type','bin'])
        for col in inputs:
            out.loc[test,col+'_half']=-.5*t.loc[test,col]
            for suffix,cols in [('_pooled',['cell_type']),('_local',['cell_type','bin'])]:
                g=train.assign(xy=train[col]*train.Y,xx=train[col]**2).groupby(cols)
                slope=broadcast(g.xy.sum()/g.xx.sum(),cols)
                out.loc[test,col+suffix]=slope*t.loc[test,col]
                if suffix=='_local':out.loc[test,col+'_beta']=slope
    return out
def evaluate(o,cohort,inputs,sections=False):
    stats=[];pairs=[]
    methods=['zero','median','cell_bin']+[i+s for i in inputs for s in ['_half','_pooled','_local']]
    assert np.isfinite(o[methods].values).all()
    for (cell,k),v in o.groupby(['cell_type','bin']):
        v=v.sort_values('element_id')
        subs={'all':v}
        if sections and k==0:
            subs.update(m0_low_SE=v[v.se_m0<=v.se_m0.median()],m0_high_SE=v[v.se_m0>v.se_m0.median()],
                        omit_top10pct_m0=v[v.m0.abs()<=v.m0.abs().quantile(.9)])
        for sub,w in subs.items():
            assert len(w)==w.element_id.nunique()
            draws=np.random.default_rng(42).integers(0,len(w),(2000,len(w)))
            err=w[methods].sub(w.Y,axis=0).abs()
            meta=dict(cohort=cohort,subset=sub,cell=cell,bp=LABELS[int(k)],n=len(w))
            for method in methods:
                z=w[method]
                stats.append(dict(**meta,model=method,mae=err[method].mean(),rmse=np.sqrt(((z-w.Y)**2).mean()),
                           rho=z.rank().corr(w.Y.rank()) if z.nunique()>1 else np.nan,
                           direction=(np.sign(z)==np.sign(w.Y)).mean(),smaller_gap=(w.N.abs()<w.C.abs()).sum()))
            for col in inputs:
                new=col+'_local'
                for base in ['zero','cell_bin',col+'_half',col+'_pooled']+([] if col=='remote' else ['remote_local']):
                    d=err[base]-err[new]
                    low,high=np.quantile(d.values[draws].mean(1),[.025,.975])
                    pairs.append(dict(**meta,base=base,candidate=new,gain=d.mean(),low=low,high=high,
                                      folds_better=(d.groupby(w.fold_id).mean()>0).sum()))
    return stats,pairs
def main():
    x=load()
    m=mothers(x)
    ext=independent()
    m=m.join(ext)
    save(m.reset_index(),'7B_inputs.tsv')
    allstats=[];pairs=[];preds=[]
    for cohort,opts in [('full',{}),('matched',{}),('balanced',dict(balanced=True)),('linear',dict(scale='linear'))]:
        t=targets(x,**opts).join(m,on=E)
        inputs=['remote','m0']
        if cohort!='full':
            t=t[t.external.notna()].copy()
            inputs.append('external')
        if cohort=='linear':
            # The alternative-scale check must use anchor estimates on the same scale.
            t['m0']=t.linear_m0
            t['external']=t.linear_external
        o=predict(t,inputs)
        stats,comp=evaluate(o,cohort,inputs,cohort in ['full','matched'])
        allstats+=stats;pairs+=comp
        preds.append(o.assign(cohort=cohort))
    save(pd.DataFrame(allstats),'7B_metrics.tsv')
    save(pd.DataFrame(pairs),'7B_comparisons.tsv')
    save(pd.concat(preds),'7B_predictions.tsv')
    print(pd.DataFrame(allstats).query('cohort=="matched" and bp=="1-5" and subset=="all"').round(4).to_string(index=False))
if __name__=='__main__':main()
