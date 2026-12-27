"""Tabulate predefined contrasts. Never treat anchors or cells as independent."""
import run as m
from run import np,pd,P,F,H,C,read,save,js,digest,dump,summarize
import itertools as it
def load(k):return pd.read_csv(P/(k+'.tsv'),sep='\t')
def analyze():
    meta,windows,rad,prof=[load(k) for k in ('anchor_center_manifest','window_audit','radius_elements','spatial_profile')]
    score=windows.query("radius==5 and included").copy()
    score['role']=np.where(score.offset==0,'anchor','pseudo')
    z=meta[meta.panel=='dual'].copy()
    counts=[]
    for row in m.hap.itertuples():
        label='complex' if not row.simple_four else 'gap_le_5' if row.gap<=5 else 'no_symmetric_controls' if row.parent not in set(z.parent) else 'included'
        counts.append(['dual',row.parent,label,row.complete_centers,row.gap])
    for r in m.cover[m.cover.offset==0].itertuples():
        counts.append(['single',r.element_id,'included' if r.used else 'incomplete_anchor_window','100',None])
    save('sample_flow',pd.DataFrame(counts,columns='panel parent status anchors gap'.split()))
    assert (pd.Series([t[2] for t in counts])!='included').sum()==4
    metrics=[];matches=[];supp=[];balances=[]
    A=prof.set_index(['parent','anchor','center'])
    for (e,a),g in score[score.panel=='dual'].groupby(['parent','anchor']):
        t=g[g.offset==0].iloc[0]
        p=g[g.offset!=0].copy()
        p['nearer']=p.dist100<t.dist100
        for key,cal in [('gc',.1),('loghits',.7),('depth',.5)]:p['diff_'+key]=(p[key]-t[key])/cal
        vals=p[['diff_gc','diff_loghits','diff_depth']].values
        p['sq']=np.sum(vals**2,1)
        p['fit']=(abs(vals)<=1).all(1)
        match=p[p.fit].sort_values('sq',kind='stable')
        matched=match.head(1)
        p['chosen']=p.index.isin(matched.index)
        p['true_rate']=t.rate;p['anchor_distance']=t.dist100;p['true_minus_pseudo']=t.rate-p.rate
        for lab in ['gc','loghits','depth','hits']:p['true_'+lab]=t[lab]
        matches.append(p)
        out=dict(parent=e,anchor=a,at100=a==100,untouched100=bool(z[(z.parent==e)&(z.anchor==a)].untouched100.iloc[0]),
            true=t.rate,pseudo=p.rate.mean(),delta=t.rate-p.rate.mean(),n_pseudo=len(p),candidates=len(match),
            matched_center=matched.center.mean(),matched_delta=t.rate-matched.rate.mean())
        subset=p[p.nearer]
        far=p[p.offset.isin(-subset.offset)]
        out.update(n_nearer=len(subset),true_minus_nearer=t.rate-subset.rate.mean(),nearer_minus_farther=subset.rate.mean()-far.rate.mean())
        for k,c in [('center100',100),('mirror100',200-a),('mirror100_5',201-a)]:
            r=A.loc[e,a,c]
            reason='central_anchor' if a==100 else r.reason if r.reason!='ok' else 'overlap' if abs(a-c)<=10 else 'ok'
            use=reason=='ok'
            out[k]=c;out[k+'_support']=reason;out[k+'_score']=r.rate if use else None
            out['true_minus_'+k]=t.rate-r.rate if use else np.nan
            supp.append(dict(parent=e,anchor=a,control=k,center=c,status=reason,true=t.rate,pseudo=r.rate if use else None,delta=out['true_minus_'+k]))
        metrics.append(out)
    metric=pd.DataFrame(metrics);match=pd.concat(matches)
    save('matched_center_metrics',match);save('dual_anchor_metrics',metric);save('position_support',supp)
    raw=load('dual_condition_scores')
    m1=raw.merge(score[score.panel=='dual'][['parent','anchor','offset']],on=['parent','anchor','offset'],validate='m:1')
    by=['parent','anchor','cell','condition']
    res=m1[m1.offset==0].set_index(by).rate-m1[m1.offset!=0].groupby(by).rate.mean()
    assert np.allclose(m.archive.set_index(by).E20.sort_index(),res.sort_index(),atol=1e-8,rtol=0)
    check=metric.merge(m.dual[['parent','anchor','E20']],on=['parent','anchor'],validate='1:1')
    assert np.allclose(check.delta,check.E20,atol=1e-8,rtol=0)
    paired=metric[metric.at100].merge(metric[~metric.at100],on='parent',suffixes=('_at','_off'),validate='1:m')
    assert len(paired)==paired.parent.nunique()==7
    for k in ['true','pseudo','delta']:paired['change_'+k]=paired[k+'_off']-paired[k+'_at']
    assert np.allclose(paired.change_delta,paired.change_true-paired.change_pseudo)
    save('paired_7',paired[['parent','anchor_at','anchor_off','true_at','pseudo_at','delta_at','true_off','pseudo_off','delta_off','change_true','change_pseudo','change_delta']])
    effects=[]
    def stat(key,group,col):
        v=group.dropna(subset=[col])
        effects.append(dict(anchors=len(v),**summarize(key,v.groupby('parent')[col].mean())))
    for name in ['change_true','change_pseudo','change_delta']:
        stat(name,paired,name)
    for name in ['true_minus_center100','true_minus_mirror100','true_minus_mirror100_5','true_minus_nearer','nearer_minus_farther']:
        stat(name,metric,name)
    for subgroup,part in [('all',metric),('off100',metric[~metric.at100])]:
        sel=part[part.matched_delta.notna()]
        stat(subgroup+'_match_original',sel,'delta')
        stat(subgroup+'_match_selected',sel,'matched_delta')
        stat(subgroup+'_match_change',sel.assign(change=sel.matched_delta-sel.delta),'change')
    save('position_comparisons',effects)
    for k in ['gc','loghits','depth','dist100','nearest_edge']:
        for label,t in [('all',match),('baseline_supported',match.groupby(['parent','anchor']).filter(lambda u:u.chosen.any())),('matched',match[match.chosen])]:
            left=score[score.panel=='dual'].query('offset==0').set_index(['parent','anchor'])[k]
            right=t.groupby(['parent','anchor'])[k].mean()
            left=left.reindex(right.index);gap=right-left
            avg=lambda a:a.groupby(level=0).mean().mean()
            balances.append([label,k,len(right),right.index.get_level_values(0).nunique(),avg(left),avg(right),avg(gap),avg(gap.abs())])
    save('matching_balance',pd.DataFrame(balances,columns='sample feature anchors parents anchor_mean control_mean signed_gap mean_abs_gap'.split()))
    feats=['from100','dist100','left','right','nearest_edge','gc','hits','depth','parent_activity','parent_gap']
    descript=[]
    score['off']=score.anchor!=100
    for (ty,off,role),g in score.groupby(['panel','off','role']):
        tab=g.groupby(['parent','anchor'])[feats].mean().groupby(level=0).mean()
        for f in feats:descript.append([ty,off,role,f,len(g),len(tab),tab[f].mean(),*tab[f].quantile([.25,.5,.75]).values])
    save('center_distributions',pd.DataFrame(descript,columns='panel off100 role variable windows parents mean q25 median q75'.split()))
    # Common-support radii comparison holds anchors AND reference offsets fixed.
    common=[]
    for (e,a),g in windows.groupby(['parent','anchor']):
        v=g[g.included]
        x=set.intersection(*(set(v.loc[v.radius==r,'offset']) for r in m.radii))
        if len(x)<3 or 0 not in x:continue
        for r in m.radii:
            t=v[(v.radius==r)&v.offset.isin(x)]
            common.append(dict(panel=g.panel.iloc[0],parent=e,anchor=a,radius=r,n_pseudo=len(t)-1,controls=','.join(map(str,sorted(x-{0}))),delta=t[t.offset==0].rate.item()-t[t.offset!=0].rate.mean()))
    shared=pd.DataFrame(common)
    save('radius_common',shared)
    sums=[]
    for scope,df in [('eligible',rad[rad.used]),('six',rad[rad.used&(rad.n_pseudo==6)]),('common',shared)]:
        for grp in ['single','dual','dual_off']:
            v=df[df.panel==grp] if grp!='dual_off' else df[(df.panel=='dual')&(df.anchor!=100)]
            for r in m.radii:
                g=v[v.radius==r]
                sums.append(dict(scope=scope,panel=grp,radius=r,anchors=len(g),n_partitions={3:27,5:1215,8:17010,10:51030}[r],
                     **summarize('agreement',g.groupby('parent').delta.mean())))
    save('window_sensitivity',sums)
    profile=[]
    for label,g in [('single',prof[prof.panel=='single']),('dual',prof[prof.panel=='dual']),('dual_off',prof[(prof.panel=='dual')&(prof.anchor!=100)])]:
        for offset,d in g[g.on_grid&(g.reason=='ok')].groupby('offset'):
            t=d.groupby('parent')[['rate','HepG2','K562']].mean()
            profile.append(dict(panel=label,offset=offset,anchors=len(d),n=len(t),**t.mean().to_dict()))
    save('spatial_summary',profile)
    tab=pd.DataFrame(sums)
    assert np.isclose(tab.query("scope=='eligible' and radius==5 and panel=='single'")['mean'].item(),8.40968959782)
    assert np.isclose(tab.query("scope=='eligible' and radius==5 and panel=='dual'")['mean'].item(),14.5523911959)
    print(pd.DataFrame(effects)[['test','anchors','n','mean','lo','hi']].round(2).to_string(index=False))
    print(tab.query("scope=='common'")[['panel','radius','anchors','n','mean','lo','hi']].round(2).to_string(index=False))
if __name__=='__main__':
    m.sources();m.history();analyze()
