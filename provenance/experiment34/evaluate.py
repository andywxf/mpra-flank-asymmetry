"""34C geometry-aware held-out scoring and refit uncertainty."""
from models import *
import gzip,csv
def stats(p,Y,L,testwt,br=None):
    # p draws x cell x type x 15 or 1. Y elements x cell x type x 15. weights draws x elem
    pavg=p.mean(-1);obs=Y.mean(-1)
    w=testwt
    num=w.sum(1)
    avg=lambda v:(w@v.reshape(len(v),-1)).reshape(len(w),*v.shape[1:])/num.reshape((len(w),)+(1,)*(v.ndim-1))
    r=pavg.mean(1);true=obs.mean(1)
    a=avg(true)
    d=100*(r[:,None,:]-true[None,:,:])
    mse=np.einsum('ij,ijk->ik',w,d*d)/num[:,None]
    mae=np.einsum('ij,ijk->ik',w,abs(d))/num[:,None]
    if br is None:
        mix=avg(Y)
        bs=(p*p-2*p*mix+mix-avg(L)*.25).mean((1,3))
    else:bs=avg(br).mean(1)
    return np.column_stack([100*a,100*r,100*(a-r),100*((a[:,0]-a[:,1])-(r[:,0]-r[:,1])),mse,mae,bs,mse.mean(1),bs.mean(1)])
keys=['obs_true','obs_pseudo','pred_true','pred_pseudo','bias_true','bias_pseudo','gap_residual','mse_true','mse_pseudo','mae_true','mae_pseudo','brier_true','brier_pseudo','mse','brier']
def ci(v):
    z=v[1:];z=z[np.isfinite(z)]
    return [v[0],len(z),*np.quantile(z,[.025,.975,.0125,.9875,.05,.95])] if len(z) else [v[0],0]+[np.nan]*6
cols=['estimate','draws','lo','hi','adjlo','adjhi','lo90','hi90']
def run_one(mode,feature):
    a,d=info();sel=d if mode=='cross' else d[d.both_barcodes]
    fold=sel.fold.values;n=len(fold)
    label=['G','H'][feature];tag=mode+'_'+label
    t=load(mode)[...,feature]
    Y,L=part_y(t);assert np.max(abs(Y.mean(-1)-types(score(t))))<1e-9
    W=weights(fold,10000 if mode=='cross' and not feature else 2000)
    K=covariances(t)
    def full_cov():
        q=[]
        for start in range(0,len(W),500):
            m=estimate(K[:,:,:5],W[start:start+500])
            q.append(m.mean(1))
        v=np.concatenate(q);S,X,D,U,V=params(v)
        r=np.divide(D,X,out=np.full_like(D,np.nan),where=X>.005)
        if tag=='cross_G':
            old=tab(checked(H/'split_cov.tsv'))
            assert np.allclose(np.array([S[0],X[0],D[0],r[0]]),old[['true','pseudo']],atol=1e-9,rtol=0)
        cc=[]
        for name,z in [('same_T',S),('C10',X),('C00',D),('r',r),('V2',U),('V3',V),('S_over_V',S/((U+V)/2)),('C00_over_S',D/S),('C10_over_S',X/S),('noise2',U-S),('noise3',V-S)]:
            for key,val in [('true',z[:,0]),('pseudo',z[:,1]),('diff',z[:,0]-z[:,1])]:
                cc.append([mode,label,name,key,*ci(val)])
        # Same hypothetical directional artifact in a fraction of the true C10; repeatable vs biological.
        for fraction in [0.,.05,.1,.2,.3]:
            corrected=(D[:,0]-fraction*X[:,0])/(X[:,0]*(1-fraction))-r[:,1]
            cc.append([mode,label,'r_minus_bias_'+str(fraction),'diff',*ci(corrected)])
        return cc
    cc=full_cov()
    totals={k:np.zeros((min(2001,len(W)) if k=='M3' else len(W),len(keys))) for k in ['M0','M1','M2','M3']}
    totals['M1_nonzero']=np.zeros((1,len(keys)))
    diagnostics=[];trainrows=[];predrows=[];params_rows=[]
    # Compact lookup table: every row predicts all elements of the held-out fold, orientations averaged.
    path=P/('lookup_'+tag+'.tsv.gz')
    with gzip.open(path,'wt',encoding='utf8',newline='') as handle:
        writer=csv.writer(handle,delimiter='\t',lineterminator='\n')
        writer.writerow('fold cell offset partition class_pair1 class_pair2 M0 M1 M2 M3 M1_nonzero'.split())
        for f in range(5):
            tr=fold!=f;te=~tr;fit=K[...,tr,:][...,tr]
            for start in range(0,len(W),200):
                w=W[start:start+200];wt=w[:,te]
                use3=start<=2000
                m=estimate(fit if use3 else fit[:,:,:5],w[:,tr])
                s,x,g,u,v=params(m);pred,c,r,xc=basic(m)
                ok=valid(m)
                for model in [0,1,2]:
                    a=stats(pred[...,model,None],Y[te],L[te],wt)
                    totals['M'+str(model)][start:start+len(a)]+=a*te.mean()
                bmin=bmax=shrunk=0;bound3=0
                if use3:
                    nm=min(2001-start,len(m))
                    pro,factor,bd=robust(m[:nm])
                    totals['M3'][start:start+nm]+=stats(pro,Y[te],L[te],wt[:nm])*te.mean()
                    shrunk=(factor<1).any(1).sum();bound3=bd.sum()
                # Latent and error component PSD for unconstrained empirical estimates. Boundary rates reported.
                unconstrained=(x>=0)&(x<=s)&(s<=np.minimum(u,v))&(g<=x)&(g>=0)
                violation=(~unconstrained).any((1,2))
                diagnostics.append([mode,label,f,start,len(w),int((~ok.all((1,2))).sum()),int(violation.sum()),int((x!=xc).any((1,2)).sum()),int(((r<0)|(r>1)).any((1,2)).sum()),int(shrunk),int(bound3),float(x.min())])
                if start:continue
                assert ok[0].all()
                means=shift_cdf(t,tr,m[0],c[0,:,:,1])
                assert np.all((means>=-1e-10)&(means<=1+1e-10))
                pm=types(means[None]).mean((-1,-2))
                bs=cdf_brier(t[te],means)
                totals['M1_nonzero']+=stats(pm,Y[te],L[te],wt[:1],bs)*te.mean()
                for j,cell in enumerate(cells):
                    for z in range(2):
                        trainrows.append([mode,label,f,cell,z,*m[0,j,z,:5],r[0,j,z],xc[0,j,z],factor[0,j],bool(unconstrained[0,j,z])])
                    for zz,off in enumerate(centers):
                        z=int(zz!=0)
                        for k in range(15):
                            row=[f,cell,off,k+1]
                            constant=[round(vv,9) for vv in (*pred[0,j,z],pro[0,j,z,k])]
                            for b1,b2 in it.product(range(9),repeat=2):
                                writer.writerow([*row,b1+1,b2+1,*constant,round(means[j,zz,k,b1,b2],9)])
                for l,id in enumerate(sel.element_id.values[te]):
                    for j,cell in enumerate(cells):
                        for z in range(2):
                            predrows.append([mode,label,id,f,cell,z,Y[te][l,j,z].mean(),L[te][l,j,z].mean(),*pred[0,j,z],pro[0,j,z].mean(),pm[0,j,z].mean()])
    diag=pd.DataFrame(diagnostics,columns='mode measure fold start n invalid psd_violation boundary_C10 boundary_r M3_lag_shrink M3_scale_bound min_C10'.split())
    save('diagnostics_'+tag,diag)
    calibration=[];testrows=[]
    for model,v in totals.items():
        assert np.isfinite(v[0]).all() and v[0,11:13].min()>=0
        for k,key in enumerate(keys):calibration.append([mode,label,model,key,*ci(v[:,k])])
    for test,model,k in [('residual_M1','M1','gap_residual'),('MSE_M1_minus_M2','M2','mse'),('Brier_M1_minus_M2','M2','brier'),('MSE_M0_minus_M1','M0','mse'),('MSE_M1_minus_M3','M3','mse')]:
        z=keys.index(k)
        v=totals[model][:,z];u=totals['M1'][:len(v),z]
        contrast=u if model=='M1' else v-u if model=='M0' else u-v
        testrows.append([mode,label,test,*ci(contrast),*ci(contrast[:2001])[2:4]])
    assert np.allclose(totals['M1'][0,:2],Y.mean((0,1,3))*100)
    print(tag,'M1 res and MSE diff',np.round(np.array([row[3:7] for row in testrows[:2]]),4),flush=True)
    return cc,calibration,testrows,trainrows,predrows,diag
def main():
    assert js(P/'identifiability.json')['empirical_ok']
    values=[[] for i in range(5)];diags=[];adjust=[];beta=[]
    for name in names:
        _,d=info();s=d if name=='cross' else d[d.both_barcodes]
        r,h=specificity(load(name),s.fold.values,name,s)
        adjust+=r;beta+=h
        for feat in [0,1]:
            tag=name+'_'+['G','H'][feat];cache=P/(tag+'_models.json')
            key=sha(P/'models.py')+sha(P/'evaluate.py')+sha(P/'shared.py')+sha(P/(name+'.npy'))+sha(P/'protocol.yaml')
            if cache.exists() and js(cache)['key']==key:
                rec=js(cache)['v'];diag=tab(P/('diagnostics_'+tag+'.tsv'))
            else:
                *rec,diag=run_one(name,feat)
                dump(cache.name,dict(key=key,v=rec))
            for pool,res in zip(values,rec):pool.extend(res)
            diags.append(diag)
    save('nuisance_summary',adjust)
    save('nuisance_slopes',pd.DataFrame(beta,columns='mode fold cell_index center_type beta_H beta_signH'.split()))
    fields=[['mode','measure','metric','type',*cols],['mode','measure','model','metric',*cols],['mode','measure','contrast',*cols,'pilot_lo','pilot_hi'],
        'mode measure fold cell pseudo S C10 C00 V2 V3 r C10_fit M3_shrink psd_raw'.split(),
        'mode measure element_id fold cell pseudo observed tie M0 M1 M2 M3 M1_nonzero'.split()]
    for v,k,col in zip(values,['covariance_estimates','calibration','paired_model_comparison','training_estimates','model_oof'],fields):
        t=pd.DataFrame(v,columns=col)
        if k=='model_oof':t.to_csv(P/'model_oof.tsv.gz',sep='\t',index=False,compression={'method':'gzip','mtime':0})
        else:save(k,t)
    t=pd.concat(diags).drop(columns='start').groupby(['mode','measure','fold']).agg({**{k:'sum' for k in diags[0].columns[4:-1]},'min_C10':'min'}).reset_index()
    save('fit_failures',t)
    save('panel_pairs',pd.DataFrame([[h+1,*list(pair[i]+1),*list(pair[j]+1)] for h,(i,j) in enumerate(zip(i1,i2))],columns='partition a1 a2 b1 b2'.split()))
if __name__=='__main__':main()
