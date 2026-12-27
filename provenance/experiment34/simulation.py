"""34B calibrated synthetic panels, before test fold fitting. No reading the test data for tuning."""
from shared import *
def run():
    rng=np.random.default_rng(42034)
    rows=[];audit=[];full=[]
    # Per mutation variance S, same-distance heterologous covariance C10, single-replicate noise variance.
    # Magnitudes are fixed working examples on the observed log2FC scale.
    setups=[('independent',0,0,0,0,False),('shared',.45,.45,0,0,False),
       ('different',.75,.45,0,0,False),('heavy',.45,.45,0,0,True),
       ('shared_bias',.45,.45,.15,0,False),('weak_denominator',.45,.45,0,1,False)]
    # Average of all 2-v-3 split cross-products = average ordered distinct replicate cross-product.
    def cov(t): # n x cell x z x rep x dist x k
        sm=t.sum(-1)
        def prod(y):
            return (y.sum(3)**2-(y*y).sum(3))/20
        a=prod(t).sum((-2,-1));b=prod(sm).sum(-1);c=prod(t.sum(-2)).sum(-1);d=prod(sm.sum(-1))
        return np.stack([a/15,(b-a)/30,(d-b-c+a)/120],-1).mean(1)
    for tag,rt,rp,artifact,weak,heavy in setups:
        n=111;draws=300
        c=np.array([.50,.004 if weak else .06]);s=np.array([.84,.16]);r=np.array([rt,rp]);noise=np.array([.22,.14])
        b=np.array([artifact,0])
        target=np.stack([s,c,c*r],1)
        assert (s>=c).all() and (c>=c*r).all()
        bs=np.zeros((draws,6));ests=[];ci=[];co=[];small=0;errors=[]
        for rep in range(draws):
            def rand(d,k):
                # shared parent effect -> correlation across two cells; shared component for pseudo-centers
                a=rng.standard_normal((113,2,7,1,d,k))
                a=np.sqrt(.65)*a+np.sqrt(.35)*rng.standard_normal((113,1,7,1,d,k))
                a[:,:,1:]=np.sqrt(.9)*a[:,:,1:]+np.sqrt(.1)*rng.standard_normal((113,2,1,1,d,k))
                if heavy:a*=np.sqrt(3/rng.chisquare(5,(113,1,1,1,1,1)))
                return a
            def spread(par):return np.sqrt(par[[0]+[1]*6])[None,None,:,None,None,None]
            t=rand(1,1)*spread(c*r)+rand(5,1)*spread(c*(1-r))+rand(5,3)*spread(s-c)
            if artifact:t+=rand(1,1)*spread(b)
            x=t+rng.standard_normal((113,2,7,5,5,3))*spread(noise)
            x=x[:111]
            xx=x-x.mean(0)
            vv=cov(xx)*n/(n-1)
            xx0=np.stack([vv[:,0],vv[:,1:].mean(1)],axis=1)
            if rep==0:
                # direct first-coordinate check over actual ten split choices
                q=xx[...,0,0];pr=np.mean([q[...,g].mean(-1)*q[...,h].mean(-1) for g,h in splits],0)
                assert np.allclose(pr,(q.sum(-1)**2-(q*q).sum(-1))/20)
            # centered influence bootstrap: resample whole parent contribution vectors; not full refit intervals
            w=rng.integers(n,size=(399,n));v=xx0.mean(0)
            z=xx0[w].mean(1)
            good=(z[...,1]>.005).all(1)
            valid=(v[:,1]>.005).all() and good.sum()>=360
            rr=v[:,2]/v[:,1]
            baseline=np.r_[v.flatten(),*rr,rr[0]-rr[1]]
            vals=np.full((399,9),np.nan);vals[:,:6]=z.reshape(399,-1)
            if valid:
                rz=z[good,:,2]/z[good,:,1]
                vals[good,6:]=np.c_[rz,rz[:,0]-rz[:,1]]
            else:
                baseline[6:]=np.nan;small+=1
            inter=np.full((2,9),np.nan)
            inter[:,:6]=np.quantile(vals[:,:6],[.025,.975],axis=0)
            if valid:inter[:,6:]=np.quantile(vals[good,6:],[.025,.975],axis=0)
            ests.append(baseline);ci.append(inter)
            full.append([tag,rep,v[0,1],v[1,1],*baseline[6:],*inter[:,8],int(good.sum()),valid])
        ests=np.array(ests);ci=np.array(ci)
        truth=np.r_[target.ravel(),r,rt-rp]
        for j,name in enumerate(['S_true','C10_true','C00_true','S_pseudo','C10_pseudo','C00_pseudo','r_true','r_pseudo','r_difference']):
            use=np.isfinite(ests[:,j]);t=truth[j];l,h=ci[use,:,j].T;est=ests[use,j]
            rows.append([tag,name,t,len(est),draws-len(est),est.mean() if len(est) else None,(est-t).mean() if len(est) else None,np.mean((l<=t)&(h>=t)) if len(l) else None,np.mean((l>0)|(h<0)) if len(l) else None])
        audit.append([tag,*s,*c,rt,rp,*noise,artifact,heavy,small])
        print('simulated',tag,'unstable',small,flush=True)
    out=pd.DataFrame(rows,columns='scenario parameter target retained unstable mean bias coverage reject_zero'.split())
    save('simulation_recovery',out)
    save('simulation_design',pd.DataFrame(audit,columns='scenario S0 Sp C10_0 C10_p r0 rp noise0 noisep common_bias_var t5 unstable'.split()))
    save('simulation_draws',pd.DataFrame(full,columns='scenario draw C10_true C10_pseudo r_true r_pseudo contrast lo hi valid_resamples valid'.split()))
    good=out[(out.parameter=='r_difference')&out.scenario.isin(['shared','different'])]
    # only empirical, repeatable components can be taken forward; shared bias and L are observationally identical
    dump('identifiability.json',dict(empirical_ok=bool((good.bias.abs()<.08).all() and (good.coverage>.80).all()),causal_ok=False,reason='A shared distance effect and a shared technical offset enter as a sum. Simulations assess estimable moments only.'))
if __name__=='__main__':run()
