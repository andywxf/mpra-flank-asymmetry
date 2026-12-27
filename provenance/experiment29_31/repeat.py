"""Independent RNA and plasmid splits; reciprocal panel scoring, keeping original element clusters."""
from run import *
from download import FILES
import aggregate
def metadata():
    rows=[]
    for code in ['ENCSR694VUM','ENCSR909JVP','ENCSR556IED']:
        a=json.loads((P/(code+'.json')).read_text())
        for x in a['files']:
            rep=x['biological_replicates']
            lib=next((v['library']['accession'] for v in a['replicates'] if [v['biological_replicate_number']]==rep),'')
            rows.append(dict(experiment=code,GEO=a['dbxrefs'][0],file=x['accession'],kind=x['output_type'],library=lib,
                            rep=','.join(map(str,rep)),bytes=x['file_size'],md5=x['md5sum'],href='https://www.encodeproject.org'+x['href']))
    save(rows,'accessions')
    assert all('OL50' in x['submitted_file_name'] for x in FILES)
    assert len(set(FILES[0]['derived_from'])&set(FILES[1]['derived_from']))==6
def inputs():
    sel=read(P/'elements.tsv')
    ids=sel.element_id.to_list()
    off=(C[:,None,None]+ds[None,:,None]*[-1,1])
    idx=pd.MultiIndex.from_product([ids,off.ravel(),[1,2,3],['R','A']])
    Z=[];mis=[];dna=[];logs=[]
    for x in FILES:
        k=x['accession'];path=P/(k+'_counts.tsv.gz')
        info=json.loads((P/(k+'_counts.json')).read_text())
        assert info['raw_md5']==x['md5sum'] and sha(path)==info['output']
        t=read(path).set_index(['element_id','offset','k','allele']).reindex(idx)
        arr=t.filter(regex='^(AC|GT|other)').values.reshape(len(ids),7,5,2,3,2,3,11)
        Z.append(arr)
        dna.append(t.DNA.values)
    arr=np.stack(Z,axis=1)
    count=arr[...,0];y=arr[...,1:]
    ok=(count.sum(-1)>0).all((1,3,4,5,6))
    valid=(count[...,:2]>0).all((1,3,4,5,6,7))
    flags=read(F/'coverage.tsv').set_index(['element_id','offset']).loc[pd.MultiIndex.from_product([ids,C])].eligible.values.reshape(len(ids),7)
    assert np.all(ok[flags]),(ok.sum(),flags.sum())
    valid=valid|~flags
    assert np.array_equal(sel.complete6.values,flags.all(1))
    y=np.where(flags[:,None,:,None,None,None,None,None,None],y,0)
    corr=np.allclose(y[:,0,...,:5],y[:,1,...,:5])
    assert corr
    used=flags[:,:,None,None,None,None].repeat(5,2).repeat(2,3).repeat(3,4).repeat(2,5)
    observed=y[:,0,...,:5].sum(-2).mean(-1)
    olddna=dna[0].reshape(observed.shape)
    match=np.isclose(observed[used],olddna[used]).mean()
    assert match>.99,match
    logs=dict(elements=len(ids),fully_eligible=int(flags.all(1).sum()),unique_constructs=int(used.sum()),
        split_complete=int(valid.all(1).sum()),DNA_mean_match=float(match),cell_plasmid_identical=corr,
        barcodes=np.quantile(count[:,0].sum(-1)[used],[0,.25,.5,.75,1]).tolist())
    print('Counts',logs,flush=True)
    (P/'mapping.json').write_text(json.dumps(logs,indent=2))
    return y,sel,flags,valid.all(1)
def tval(raw,cols):
    # Shape element, cell, centre, distance, side, class, allele, sample
    both=raw.reshape(*raw.shape[:-1],2,5)
    mean=both[...,cols].mean(-1)
    lfc=np.log2((mean[...,1]+.5)/(mean[...,0]+.5))
    g=lfc[...,1]-lfc[...,0]
    return g[:,:,:,:,1]-g[:,:,:,:,0]
def sign(t):
    return np.sign(t[...,pairs[:,0],:,None]+t[...,pairs[:,1],None,:]).mean((-1,-2))
def compare(g,h):
    return 50+25*((g[...,A]*h[...,B]).mean(-1)+(h[...,A]*g[...,B]).mean(-1))
def norm(y):
    totals=y.sum((0,2,3,4,5,6))
    scale=totals.reshape(2,2,5).mean(2).repeat(5,1)/totals
    return y*scale[None,:,None,None,None,None,None,:]
def analyze(y,sel,flags,valid):
    allcounts=norm(y.sum(-2))
    halves=[norm(y[...,i,:]) for i in range(2)]
    t=tval(allcounts,np.arange(5));sc=sign(t)
    total=compare(sc,sc)
    assert np.allclose(total,agreement(t)[0])
    # Verify reciprocal mask calculations directly including all 1215 choices.
    mask=read(R/'experiment13/masks.tsv').query('design=="disjoint"')
    left,right=[np.array([list(map(int,x.split(','))) for x in mask[k]]) for k in ['A','B']]
    assert len(left)==1215
    conditions={'pooled':[total],'within':[],'cross':[],'barcode_cross':[]}
    paired=[];rows=[]
    ok=flags.all(1)
    for i,ij in enumerate(itertools.combinations(range(5),2)):
        g=list(ij);h=sorted(set(range(5))-set(g))
        a,b=tval(allcounts,g),tval(allcounts,h)
        sa,sb=sign(a),sign(b)
        within=(compare(sa,sa)+compare(sb,sb))*.5
        cross=compare(sa,sb)
        if i==0:
            u,v=[x[ok,:2,0].reshape(-1,15) for x in (a,b)]
            direct=50+25*sum(np.mean(np.sign(x[:,left].mean(-1))*np.sign(w[:,right].mean(-1)),1) for x,w in [(u,v),(v,u)])
            assert np.allclose(direct,cross[ok,:,0].ravel())
        strict=.5*sum(compare(sign(tval(halves[j],g)),sign(tval(halves[1-j],h))) for j in [0,1])
        for label,r in [('within',within),('cross',cross),('barcode_cross',strict)]:
            conditions[label].append(r)
            e=ok if label!='barcode_cross' else ok&valid
            rows.append(dict(group1=','.join(str(x+1) for x in g),group2=','.join(str(x+1) for x in h),
                       kind=label,n=e.sum(),anchor=r[e,:,0].mean(),pseudo=r[e,:,1:].mean(),gap=(r[e,:,0]-r[e,:,1:].mean(2)).mean()))
        paired.append((a[ok],b[ok]))
    save(rows,'split_detail')
    out=[];per=[]
    for label,v in conditions.items():
        r=np.mean(v,0)
        ww=flags.astype(float);ww[:,0]=0;ww/=ww.sum(1,keepdims=True)
        anchor=r[:,:,0];pseudo=(r*ww[:,None]).sum(-1)
        for typ,mask in [('six',ok),('eligible',np.ones(len(ok),bool))]:
            if label=='barcode_cross':mask=mask&valid
            assert mask.any()
            w=weights(sel.fold.values[mask],10000)
            for j,name in enumerate(['both',*cells]):
                obs=(anchor[mask]-pseudo[mask])
                row=obs.mean(1) if j==0 else obs[:,j-1]
                tr=anchor[mask].mean(1) if j==0 else anchor[mask,j-1]
                q=metric(w@row/len(row))
                out.append(dict(sample=typ,kind=label,cell=name,n=len(row),anchor=tr.mean(),pseudo=(tr-row).mean(),positive=(row>0).sum(),**q))
        per.append(pd.DataFrame(dict(element_id=sel.element_id,fold=sel.fold,complete6=ok,both_barcodes=valid,kind=label,
            true_H=anchor[:,0],pseudo_H=pseudo[:,0],true_K=anchor[:,1],pseudo_K=pseudo[:,1],gap=(anchor-pseudo).mean(1))))
    save(out,'replication');save(pd.concat(per),'replication_elements')
    print(pd.DataFrame(out).query('sample=="six" and cell=="both"').round(4).to_string(index=False),flush=True)
    # Polarization of quadratic moments gives the symmetrized between-split covariance.
    # Distinct means per split, cell, centre and coordinate are removed for every draw.
    w=weights(sel.fold.values[ok],10000)
    u,v=(np.stack([x[0] for x in paired],1),np.stack([x[1] for x in paired],1))
    u=u.reshape(len(u),10,2,7,15);v=v.reshape(u.shape)
    def reduced(x):
        return x.reshape(len(x),10,2,7,5,3)
    raw=((moments(reduced(u+v))[...,:3]-moments(reduced(u-v))[...,:3])/4).mean((1,2))
    n=len(u);parts=[]
    for j in range(0,len(w),128):
        a=w[j:j+128]
        x=mean(a,u)/n;y=mean(a,v)/n
        offset=((moments(reduced(x+y))[...,:3]-moments(reduced(x-y))[...,:3])/4).mean((1,2))
        parts.append((mean(a,raw)-n*offset)/(n-1))
    cov=np.vstack(parts)
    c=np.stack([cov[:,0],cov[:,1:].mean(1)],axis=1)
    stats=[]
    for k,r in [('same_T',c[:,:,0]),('C10',c[:,:,1]),('C00',c[:,:,2]),('C00/C10',c[:,:,2]/c[:,:,1])]:
        good=(c[:,:,1]>0).all(1) if '/' in k else np.ones(len(c),bool)
        assert good[0]
        stats.append(dict(metric=k,true=r[0,0],pseudo=r[0,1],nonpositive_C10=int(((c[:,:,1]<=0).any(1)).sum()),**metric(r[good,0]-r[good,1])))
    save(stats,'split_cov')
    print(pd.DataFrame(stats).round(5).to_string(index=False))
def main():
    metadata()
    freeze=[P/x for x in ['repeat.py','replicate_protocol.md','aggregate.py','ENCSR694VUM.json','ENCSR909JVP.json','ENCSR556IED.json','ENCFF658STL.json','run.py']]
    (P/'repeat_freeze.json').write_text(json.dumps({x.name:sha(x) for x in freeze},indent=2))
    analyze(*inputs())
if __name__=='__main__':main()
