"""34A. Preserve repeated observations and split assignments within element."""
from shared import *
def audit(y,flags,ol):
    a,d=info()
    total=y.sum(-2);raw=total[...,1:]
    ok=np.broadcast_to(flags[:,:,None,None,None,None],total[:,0,...,0].shape)
    rows=[]
    for label,ct in zip(['all','AC','GT'],[total,y[...,0,:],y[...,1,:]]):
        x=ct[...,1:];_,scale=norm(x)
        for j,c in enumerate(cells):
            b=ct[:,j,...,0][ok]
            for s in range(10):
                col=x[:,j,...,s][ok]
                rows.append([label,c,'shared_plasmid' if s<5 else c+'_RNA',s%5+1,len(b),int(b.sum()),int((b==0).sum()),np.median(b),int(col.sum()),int((col==0).sum()),scale[j,s]])
    save('count_qc',pd.DataFrame(rows,columns='pool cell source rep constructs barcodes absent median_barcodes total zeros scale'.split()))
    # scalar check 5 distances x 2 sides x 2 alleles, split versus independent T cache
    sn=a.index[a.complete6][0];seq=ol.reshape(113,7,5,2,3,2)
    scale=norm(raw)[1][0];out=[]
    for i in range(5):
        vals=[]
        for side in range(2):
            fs=[]
            for allele in range(2):
                idx=(sn,0,0,i,side,1,allele)
                v=raw[idx]
                dna=sum(float(v[j])*scale[j] for j in [0,1])/2
                rna=sum(float(v[j])*scale[j] for j in [5,6])/2
                f=np.log2((rna+.5)/(dna+.5));fs.append(f)
                out.append([seq[sn,0,i,side,1,allele],i+1,side,allele,*v[[0,1,5,6]],*scale[[0,1,5,6]],dna,rna,f])
            vals.append(fs[1]-fs[0])
        T=vals[1]-vals[0]
        assert abs(load('cross')[0,0,0,0,0,i,1,0]-T)<1e-10
        for l in range(4):out[-4+l].extend([vals[l//2],T])
    save('manual20',pd.DataFrame(out,columns='oligo d right A dna1 dna2 rna1 rna2 sd1 sd2 sr1 sr2 dna rna log2FC G T'.split()))
def historical():
    old=tab(checked(S/'activity_elements.tsv')).query("cell=='both'")
    return {k:old[old['mode']==v].set_index('parent') for k,v in zip(names,['cross','barcode_cross'])}
def downsample(y,flags):
    a,d=info();keep=(a.complete6&a.both_barcodes).values;fold=a.fold.values[keep]
    old=historical();ids=a.element_id[keep]
    raw=y.sum(-2)[...,1:];tot=raw.sum(tuple([0,2,3,4,5,6]))
    target=y[...,:2,1:].sum(-2).sum((0,2,3,4,5,6))/2
    p=target/tot;assert np.all(p<=.5+1e-10) and np.array_equal(p[0,:5],p[1,:5])
    save('depth_target',[dict(cell=c,col=l+1,original=tot[j,l],target=target[j,l],prob=p[j,l]) for j,c in enumerate(cells) for l in range(10)])
    records=[];dist=[];out=[]
    for seed in range(42,62):
        rng=np.random.default_rng(seed)
        z=rng.binomial(raw,p[None,:,None,None,None,None,None,:]);z[:,1,...,:5]=z[:,0,...,:5]
        t=parts([norm(z)[0][keep]])
        z=z[keep]
        for v,name in enumerate(['G','H']):
            val=score(t[...,v]);dif=delta(val)
            records.append([seed,name,len(dif),*list(types(val).mean((0,1))*100),dif.mean(),int((z==0).sum()),int((z[...,:5].sum(-1)==0).sum()),int((z[...,5:].sum(-1)==0).sum()),int((z.sum(-1)==0).sum()),z.sum()])
            dist.extend(zip([seed]*len(ids),[name]*len(ids),ids,dif))
    sub=pd.DataFrame(dist,columns='seed measure element_id gap'.split());save('depth_elements',sub)
    save('depth_sensitivity',pd.DataFrame(records,columns='seed measure n anchor pseudo gap zero_entries no_DNA_cell_construct no_RNA_cell_construct no_reads_cell_construct retained_reads_including_shared_DNA'.split()))
    for name in ['G','H']:
        original,strict=[old[k].loc[ids,name+'_gap'].values for k in names]
        thin=sub[sub.measure==name].groupby('element_id').gap.mean().loc[ids].values
        for k,v in [('full',original),('thin',thin),('strict',strict),('thin-full',thin-original),('strict-thin',strict-thin),('strict-full',strict-original)]:
            out.append(dict(measure=name,contrast=k,**summarize(v,fold)))
    save('depth_summary',out)
def hash_qc():
    a,d=info();base=historical()
    out=[];details=[];qualities=[];full=[]
    for seed in [None,42,43,44]:
        y,flags,ol=raw(seed)
        ok=a.complete6.values
        valid=ok&(y[...,:2,0]>0).all((1,2,3,4,5,6,7))
        if seed is None:assert valid.sum()==102
        label='AC_GT' if seed is None else str(seed)
        for cell,f in enumerate(files):
            if seed is None:
                mt=js(P/(f+'_hash.json'))
                for c,tot,zero in zip(mt['order'],mt['total'],mt['zeros']):full.append([f,c,mt['rows'],tot,zero])
            for j in [0,1]:
                x=y[ok,cell,...,j,:].reshape(-1,11)
                qualities.append([label,cells[cell],j,len(x),int((x[:,0]==0).sum()),float((x[:,0]==0).mean()),x[:,0].sum(),np.median(x[:,0]),x[:,1:6].sum(),x[:,6:].sum(),valid.sum()])
        if seed is None:continue
        mask=ok.copy();mask[ok]=valid[ok]
        arr=[norm(y[...,j,1:])[0][mask] for j in [0,1]]
        if not mask.any():continue
        t=parts(arr);ids=a.element_id[mask].values
        for k,name in enumerate(['G','H']):
            diff=delta(score(t[...,k]))
            for id,v in zip(ids,diff):details.append([seed,name,id,v])
    x=pd.DataFrame(details,columns=['seed','measure','element_id','delta'])
    for name in ['G','H']:
        scores=x[x.measure==name].pivot(index='element_id',columns='seed',values='delta')
        scores['AC_GT']=base['strict'][name+'_gap']
        # union indices for original eligibility
        scores=scores.reindex(d.element_id)
        scores['AC_GT']=base['strict'][name+'_gap']
        scores['full']=base['cross'][name+'_gap']
        fold=d.set_index('element_id').fold
        for kind in ['eligible','common_all']:
            for label in [42,43,44,'AC_GT']:
                s=(scores if kind=='eligible' else scores.dropna())[label].dropna()
                if not len(s):continue
                for comp,v in [('delta',s),('minus_full',s-scores.loc[s.index,'full'])]:
                    out.append(dict(measure=name,group=label,sample=kind,contrast=comp,**summarize(v.values,fold.loc[v.index])))
    save('barcode_splits',out);save('barcode_coverage',pd.DataFrame(qualities,columns='group cell half constructs no_barcode mismatch_fraction barcodes median_per_construct DNA RNA n_complete'.split()))
    save('barcode_elements',x);save('raw_column_qc',pd.DataFrame(full,columns='accession column rows total zeros'.split()))
def strata(y,flags):
    a,d=info();fold=d.fold.values
    raw=y.sum(-2)[...,1:]
    x=norm(raw)[0][a.complete6]
    n=len(x)
    out=[];values=[]
    for feature,name in enumerate(['G','H']):
        cached=load('cross')[...,feature]
        orig=delta(score(cached))
        tally={}
        for selector in range(5):
            other=sorted(set(range(5))-{selector})
            st=statsT(x,[selector])[...,feature]
            strength=np.abs(st[:,:,0]).mean((1,2,3))
            depth=np.log1p(x[:,:,0,...,selector]).mean((1,2,3,4,5))
            test=[]
            for r in other[1:]:
                g=[other[0],r];h=sorted(set(other)-set(g))
                u,v=[panels(statsT(x,q)[...,feature]) for q in [g,h]]
                test.append(compare(u,v))
            vals=delta(np.mean(test,axis=0))
            for typ,data in [('T_abs',strength),('DNA',depth),('all',np.zeros(n))]:
                bins=[np.arange(n)] if typ=='all' else np.array_split(np.argsort(data,kind='stable'),3)
                for b,idx in enumerate(bins):
                    key=(typ,b+1);num,den=tally.setdefault(key,(np.zeros(n),np.zeros(n)))
                    num[idx]+=vals[idx];den[idx]+=1
                    for i in idx:values.append([name,selector+1,d.element_id.iloc[i],typ,b+1,data[i],vals[i]])
        w=weights(fold);ratios={}
        for (typ,b),(num,den) in tally.items():
            z=(w@num)/(w@den);ratios[typ,b]=z
            lo,hi=np.quantile(z[1:],[.025,.975])
            out.append([name,typ,str(b),int((den>0).sum()),int(den.sum()),z[0],lo,hi])
        for typ in ['T_abs','DNA','all']:
            z=ratios[typ,3]-ratios[typ,1] if typ!='all' else ratios[typ,1]-w@orig/n
            out.append([name,typ,'3-1' if typ!='all' else '2v2_minus_2v3',n,5*n,z[0],*np.quantile(z[1:],[.025,.975])])
    save('reliability_strata',pd.DataFrame(out,columns='measure stratifier group parents memberships delta lo hi'.split()))
    save('reliability_membership',pd.DataFrame(values,columns='measure selector element_id stratifier group predictor heldout_delta'.split()))
def nulls():
    records=[];dist=[];marg=[]
    for mode in names:
        t=load(mode);n=len(t)
        for feature,lab in enumerate(['G','H']):
            v=t[...,feature]
            # Simultaneous reversal at all five distances has identical sign agreement.
            lut=np.empty((n*14,16))
            for i,signs in enumerate(it.product([-1,1],repeat=4)):
                lut[:,i]=score(v*np.array([1,*signs])[:,None]).ravel()
            rng=np.random.default_rng(42)
            r=lut[np.arange(n*14)[None],rng.integers(16,size=(2000,n*14))].reshape(2000,n,2,7)
            sim=100*types(r.reshape(-1,2,7)).reshape(2000,n,2,2).mean((1,2))
            g=sim[:,0]-sim[:,1]
            dist.extend([[mode,lab,i+1,x,y,x-y] for i,(x,y) in enumerate(sim)])
            obs=types(score(v)).mean((0,1))*100
            cross=[];ind=[]
            # Marginals are conditional on exact distance pair, classes, group, cell and physical center.
            for zz in range(7):
                x=v[:,:,zz];sig=np.sign(x[...,pair[:,0],:,None]+x[...,pair[:,1],None,:])
                z=sig.mean((5,6))
                left,right=z[...,0,:],z[...,1,:]
                ma,mb=left.mean(0),right.mean(0)
                same=compare(left,right).mean()
                independent=compare(ma,mb).mean()
                off=(n*independent-same)/(n-1)
                cross.append(100*off);ind.append(100*independent)
                for side in [0,1]:
                    p=sig[:,:,:,side]
                    marg.append([mode,lab,centers[zz],side+1,(p>0).mean(),(p==0).mean(),(p<0).mean(),ind[-1],cross[-1]])
            records.append([mode,lab,*obs,obs[0]-obs[1],*sim.mean(0),g.mean(),*np.quantile(g,[.025,.975]),ind[0],np.mean(ind[1:]),cross[0],np.mean(cross[1:]),cross[0]-np.mean(cross[1:])])
    save('sign_null',pd.DataFrame(records,columns='mode measure anchor pseudo observed null_anchor null_pseudo null_gap q025 q975 marginal_anchor marginal_pseudo other_anchor other_pseudo other_gap'.split()))
    save('null_draws',pd.DataFrame(dist,columns='mode measure draw anchor pseudo gap'.split()))
    save('marginal_signs',pd.DataFrame(marg,columns='mode measure center group p_plus p_zero p_minus independence other'.split()))
def main():
    y,f,ol=raw();audit(y,f,ol);strata(y,f);downsample(y,f);nulls()
if __name__=='__main__':main()
