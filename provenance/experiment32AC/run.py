"""python -X utf8 experiment32AC/run.py. Reuse only verified gate arrays and original manifests."""
from audit import *
import bridge as b
import csv
def load_gate():
    q=prepare()
    path=P/'gate_cache.npz'
    if not (path.exists() and (P/'gate_pass.json').exists() and js(P/'gate_pass.json')==dict(cache=sha(path),audit=sha(P/'audit.py'),bridge=sha(P/'bridge.py'),inputs=sha(P/'input_sha256.json'))):
        b.gate(q)
    z=np.load(path)
    b.matrices(q)
    b.T=z['T'];b.Y=[z['Y'+str(i)] for i in range(3)]
    b.idx,b.ib,b.ic=b.masks()
    bar=b.rep.query("kind=='barcode_cross'").both_barcodes.values
    b.cohorts=dict(published=np.ones(b.n,bool),cross=b.first,barcode_cross=b.first&bar)
    # Second arithmetic check based on the printed audit sheet.
    r=read(P/'spot_20.tsv')
    expected=[-.191261,.585732,-1.159119,-.124207,-.419950,-.703251,-.109851,-.278142,.435418,-.246131,1.252658,.023352,.449076,1.483273,.594048,.110109,-.322084,.121011,.450703,.443547]
    assert np.max(abs((r.A-r.R).values-expected))<0.000001
    check=[(6*(574+540)-3735-5171)/14580*100,(6*(585+800)-3594-4551)/14580*100]
    assert np.allclose(check,b.e.E20.values[:2],atol=1e-9)
    return z
def timing(pairs):
    n=0
    for t in [t for pair in pairs for t in pair]:
        # Every panel uses two distinct distances. Only nonzero tiny means can alter scores.
        for i,j in it.combinations(range(5),2):
            d=np.abs(t[...,i,:,None]+t[...,j,None,:])/2
            n+=np.count_nonzero((d>0)&(d<=1e-12))
    return int(n)
def stats(mode,which,data,mask,split,cell,arr,comparisons=True):
    # arr = elements x 4 designs x (true, pseudo, gap)
    n0=len(arr);fold=b.e.fold.values[mask]
    vals=arr[...,2]
    keys=list(b.design)
    if comparisons:
        keys+=['A-Full','B-A','C-B','C-Full']
        vals=np.column_stack([vals,np.diff(vals,axis=1),vals[:,3]-vals[:,0]])
    rng=np.random.default_rng(42)
    if mode=='published':
        draws=rng.integers(n0,size=(10000,n0))
        w=np.zeros((len(draws),n0),dtype=int)
        np.add.at(w,(np.arange(len(draws))[:,None],draws),1)
    else:
        w=np.zeros((10000,n0))
        for h in range(5):
            ix=np.where(fold==h)[0]
            if len(ix):w[:,ix]=rng.multinomial(len(ix),np.full(len(ix),1/len(ix)),10000)
    lo,hi=np.quantile(w@vals/n0,[.025,.975],axis=0)
    for j,k in enumerate(keys):
        val=vals[:,j]
        data.append(dict(mode=mode,scope=which,split=split,cell=cell,contrast=k,n=n0,
            anchor=arr[:,j,0].mean() if j<4 else None,pseudo=arr[:,j,1].mean() if j<4 else None,
            delta=val.mean(),lo=lo[j],hi=hi[j],median=np.median(val),positive=int((val>1e-9).sum()),zero=int((abs(val)<=1e-9).sum()),sd=np.std(val,ddof=1)))
def main():
    z=load_gate()
    out=[];rows=[];zeros=[];extra=[]
    def add(mode,mask,split,vals,tol):
        m=b.collapse(vals,mask)
        t=b.collapse(tol,mask)
        for j,name in enumerate(['both',*cells]):
            a=m.mean(1) if not j else m[:,j-1]
            tt=t.mean(1) if not j else t[:,j-1]
            stats(mode,'eligible',out,mask,split,name,a)
            if mode=='published':
                stats(mode,'common6',out,b.first,split,name,a[b.first])
            for k,label in enumerate(b.design):
                zeros.append([mode,split,name,label,len(a),a[:,k,2].mean(),tt[:,k,2].mean(),np.max(abs(tt[:,k,2]-a[:,k,2]))])
        for i,num in enumerate(np.where(mask)[0]):
            for j,name in enumerate(cells):
                for k,label in enumerate(b.design):
                    rows.append([mode,split,b.ids[num],b.e.fold.iloc[num],bool(b.first[num]),name,label,*m[i,j,k],vals[i,j,1,k],vals[i,j,2,k],t[i,j,k,2]])
        return m
    with (P/'bridge_panel_scores.tsv').open('w',encoding='utf8',newline='') as handle:
        writer=csv.writer(handle,delimiter='\t',lineterminator='\n')
        writer.writerow(['mode','split','element_id','cell','center','n_panels','C_23_45','C_24_35','C_25_34','score_eighths_in_panel_key_order'])
        for mode in b.modes:
            mask=b.cohorts[mode];data=z[mode];acc=[];alts=[]
            for pos,(split,pairs) in enumerate(b.runs(mode)):
                # A complete window whose mirror failed is also out of the control set.
                codes=np.where(b.flags[mask][:,None,:,None],data[pos],np.uint8(255))
                assert np.array_equal((codes!=255).all(axis=(1,3)),b.flags[mask])
                assert (codes[codes!=255]<=8).all()
                for i,num in enumerate(np.where(mask)[0]):
                    for j,cell in enumerate(cells):
                        for l,c in enumerate(C):
                            if not b.flags[num,l]:continue
                            v=codes[i,j,l]
                            writer.writerow([mode,split,b.ids[num],cell,c,1215,*list(v[b.ic]/8), 'v'+(v+48).tobytes().decode('ascii')])
                base=codes.astype(float);base[base==255]=np.nan
                vals=b.center_score(base)
                cnt=timing(pairs)
                a=b.center_score(b.panel_score(pairs,True)) if cnt else vals
                extra.append([mode,split,cnt])
                acc.append(vals);alts.append(a)
                if mode!='published':add(mode,mask,split,vals,a)
            m=add(mode,mask,'all',np.mean(acc,axis=0),np.mean(alts,axis=0))
            ref=b.e.E20.values if mode=='published' else b.rep[b.rep.kind==mode].gap.values[mask]
            assert np.allclose(m[:,:,0,2].mean(1),ref,atol=1e-8,rtol=0)
    summary=pd.DataFrame(out)
    save('bridge_summary',summary)
    save('bridge_element_metrics',pd.DataFrame(rows,columns='mode split element_id fold complete6 cell design anchor pseudo delta left15 right15 delta_eps'.split()))
    save('tolerance_sensitivity',pd.DataFrame(zeros,columns='mode split cell design n zero_exact eps_1e12 max_element_change'.split()))
    save('tolerance_counts',pd.DataFrame(extra,columns='mode split tiny_nonzero_means'.split()))
    # Separate estimator check, the 5-column pooled assay estimate in the 111 complete elements.
    y=b.Y[0];t=b.tv(y,list(range(5)))
    pooled=b.collapse(b.center_score(b.panel_score([(t,t)])),b.first).mean(1)
    published=b.collapse(b.center_score(np.where(z['published'][0]==255,np.nan,z['published'][0].astype(float))),b.cohorts['published']).mean(1)[b.first]
    assert round(pooled[:,0,2].mean(),2)==8.65
    res=[]
    for title,m in [('published',published),('pooled5',pooled),('pooled5-published',pooled-published)]:
        for i,k in enumerate(b.design):
            v=m[:,i,2];lo,hi=b.boot(v)[:2]
            res.append([title,k,len(v),v.mean(),lo,hi])
    save('estimator_sensitivity',pd.DataFrame(res,columns='mode design n delta lo hi'.split()))
    focus=summary.query("cell=='both' and split=='all'")
    assert np.allclose(focus.query("mode=='published' and scope=='eligible' and contrast=='Full'")[['lo','hi']].values,b.boot(b.e.E20.values)[:2])
    assert len(rows)==8*(113+11*(111+102))
    print(focus[['mode','scope','contrast','n','delta','lo','hi']].round(3).to_string(index=False))
    dump(P/'bridge_done.json',dict(cache=sha(P/'gate_cache.npz'),files={p.name:sha(p) for p in P.glob('*.tsv')},commit=js(P/'freeze.json')['commit']))
if __name__=='__main__':main()
