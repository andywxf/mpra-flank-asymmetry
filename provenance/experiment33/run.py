"""Experiment 33. Run python -X utf8 experiment33/run.py from project root."""
import sys,io,hashlib,json,itertools as it,ast,datetime,tempfile,shutil,subprocess,platform
from pathlib import Path
from functools import lru_cache
import pandas as pd,numpy as np
P=Path(__file__).resolve().parent;R=P.parent
F=R/'experiment19_22';H=R/'experiment29_31';D=R/'data_satmut';V=R/'experiment7_v2'
sys.path.insert(0,str(V))
import prepare as pwm
C=[0,-15,15,-30,30,-45,45];radii=[3,5,8,10];cells=['HEPG2','K562']
def js(p):return json.loads(p.read_text(encoding='utf8'))
def dump(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf8')
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(name,data):
    pd.DataFrame(data).to_csv(P/(name+'.tsv'),sep='\t',index=False,float_format='%.12g',lineterminator='\n')
def freeze():
    files=[P/'protocol_33.yaml',P/'run.py']
    code={p.name:digest(p) for p in files}
    if (P/'freeze.json').exists():
        old=js(P/'freeze.json')
        if code==old['files']:
            assert digest(P/'source.bundle')==old['bundle'];return old
        for k in ['freeze.json','source.bundle']:shutil.copy2(P/k,P/(old['git'][:9]+'_'+k))
    with tempfile.TemporaryDirectory() as d:
        def git(*args):
            return subprocess.check_output(['git','-c','core.autocrlf=false','-c','user.name=Analysis snapshot','-c','user.email=local@localhost','-c','commit.gpgsign=false',*args],cwd=d,text=True).strip()
        git('init','-q','-b','snapshot')
        for f in files:shutil.copyfile(f,Path(d)/f.name)
        git('add','--all');git('commit','-qm','Experiment 33 positional controls')
        git('bundle','create','33.bundle','--all');shutil.copyfile(Path(d)/'33.bundle',P/'source.bundle')
        data=dict(git=git('rev-parse','HEAD'),bundle=digest(P/'source.bundle'),files=code,time=datetime.datetime.now().astimezone().isoformat(),python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__)
        dump(P/'freeze.json',data);return data
def sources():
    global expected,stamp
    expected=js(F/'manifest.json')['files']
    assert digest(F/'prepared.json')==expected['experiment19_22/prepared.json']
    expected.update(js(F/'prepared.json')['inputs'])
    expected.update({'experiment29_31/'+k:v for k,v in js(H/'manifest.json').items()})
    expected.update({'experiment32AC/'+k:v for k,v in js(R/'experiment32AC/final_manifest.json')['files'].items()})
    stamp={}
    for p in [F/'prepared.json',V/'prepare.py',pwm.PFM,R/'results/motif_clusters.tsv',R/'experiment32AC/protocol_v2.yaml',F/'run.py',H/'run.py']:
        k=p.relative_to(R).as_posix();stamp[k]=digest(p);assert stamp[k]==expected[k],k
def read(p,cols=None):
    k=p.relative_to(R).as_posix()
    data=p.read_bytes();stamp[k]=hashlib.sha256(data).hexdigest()
    assert stamp[k]==expected[k],k
    return pd.read_csv(io.BytesIO(data),sep='\t',compression='gzip' if p.suffix=='.gz' else None,usecols=cols.split() if cols else None)
def bootstrap(x,seed=42):
    x=np.array(x,float);n=len(x)
    if n<5:return [np.nan,np.nan]
    return np.quantile(np.random.default_rng(seed).choice(x,(10000,n)).mean(1),[.025,.975])
def summarize(label,x,seed=42):
    x=pd.Series(x).dropna()
    lo,hi=bootstrap(x,seed)
    return dict(test=label,n=len(x),mean=x.mean(),lo=lo,hi=hi,positive=int((x>1e-9).sum()),median=x.median())
def history():
    global hap,dual,cover,win,folds,inc,archive
    hap=read(F/'haplotypes.tsv');dual=read(H/'dual_positions.tsv')
    cover=read(F/'coverage.tsv');folds=read(F/'elements.tsv').set_index('element_id')
    win=read(F/'windows.tsv').set_index(['element_id','cell','offset'])
    inc=cover[(cover.offset==0)&cover.used].element_id.tolist()
    assert inc==list(folds.index) and len(inc)==113 and len(cover)==114*7
    assert (cover[cover.used].element_id.map(folds.fold)==cover[cover.used].fold).all()
    assert len(hap)==14 and len(dual)==22 and dual.parent.nunique()==11
    archive=read(F/'dual_effects.tsv')
    assert len(archive)==88 and not archive.duplicated(['parent','anchor','condition','cell']).any()
    arch=archive.groupby(['parent','anchor']).E20.mean()
    assert np.allclose(arch.loc[pd.MultiIndex.from_frame(dual[['parent','anchor']])],dual.E20,atol=1e-8,rtol=0)
    t=read(H/'dual_summary.tsv').query("metric=='E20'").set_index('group')
    check=[]
    def verify(name,v):
        a=summarize(name,v,2932)
        assert np.allclose([a[k] for k in ['n','mean','lo','hi']],t.loc[name,['n','estimate','lo','hi']].values.astype(float),atol=1e-8,rtol=0),name
        check.append(a)
    for key,mask in [('all',dual.used),('untouched',dual.all_away),('at100',dual.anchor==100),('off100',dual.anchor!=100)]:
        verify(key,dual[mask].groupby('parent').E20.mean())
    y=dual.pivot_table(index='parent',columns=dual.anchor==100,values='E20').dropna()
    for name,v in [('paired_off',y[False]),('paired_at',y[True]),('paired_off_minus_at',y[False]-y[True])]:verify(name,v)
    save('reused_31',check)
    print('Verified archived 22/31 on 11 parents, 13 untouched anchors, 7 paired parents.',flush=True)
def prepare():
    # Only selected columns of original files. No barcode counts needed.
    global single,meta,sa,da,par,seq,ps
    single=read(F/'activities.tsv.gz','element_id cell_type offset k A R depth')
    assert len(single)==136052 and single.element_id.nunique()==114
    sa={e:g for e,g in single.groupby('element_id') if e in inc}
    da=read(F/'dual_cache.tsv.gz')
    assert not da.duplicated(['sat_ref_parent','cell_type','mut_pos','mut_base','allele']).any()
    # Read compressed bytes once. Retain only parental rows and dual depth metadata.
    meta=read(D/'satmut.txt.gz','ID cell_type sat_ref_parent allele pos1 pos2 oligomut mut_pos mut_base DNA_mean log2FC')
    par=meta[meta.oligomut.eq('m0') & meta.sat_ref_parent.isin(set(inc)|set(dual.parent))].copy()
    seqs=read(D/'satmut_sequences.txt.gz','final_id sequence')
    seq=seqs[seqs.final_id.isin(par.ID)].drop_duplicates().set_index('final_id').sequence
    assert seq.index.is_unique
    par['seq']=par.ID.map(seq);assert par.seq.str.len().eq(200).all()
    keys=['cell_type','sat_ref_parent','allele','mut_pos','mut_base']
    tmp=meta[meta.sat_ref_parent.isin(dual.parent)&meta.oligomut.ne('m0')]
    da=da[da.sat_ref_parent.isin(dual.parent)].merge(tmp[keys+['DNA_mean','log2FC']],on=keys,suffixes=['','_raw'],validate='1:1',how='left')
    assert len(da)==len(tmp) and np.allclose(da.log2FC,da.log2FC_raw,atol=1e-10,rtol=0)
    da={e:g for e,g in da.groupby('sat_ref_parent')}
    ps=pwm.matrices()
    dump(P/'inputs.json',stamp)
def build(e,isdual):
    p=par[par.sat_ref_parent==e];alleles=['RR','AR','RA','AA'] if isdual else ['R','A']
    seqs=np.stack([pwm.encode(p[p.allele==k].seq.unique().item()) for k in alleles])
    act=p.pivot(index='cell_type',columns='allele',values='log2FC').loc[cells,alleles].values
    if isdual:
        aa=list(map(int,hap.set_index('parent').loc[e].complete_centers.split(',')))
        assert np.array_equal(np.flatnonzero(seqs[0]!=seqs[3])+1,sorted(aa))
        for j in [0,1]:assert np.array_equal(np.flatnonzero(seqs[0]!=seqs[j+1])+1,[aa[j]])
        genome=[int(p.pos1.iloc[0]),int(p.pos2.iloc[0])]
        assert genome[0]-aa[0]==genome[1]-aa[1]
        g=da[e].copy();pos=g.mut_pos.to_numpy(int)
        g['k']=(seqs[0,pos-1]^g.mut_base.map(dict(zip('ACGT',range(4)))).to_numpy(int))+0
        g=g.loc[~g.mut_pos.isin(aa)&(g.k>0)]
        ix=pd.MultiIndex.from_product([range(201),range(1,4),cells,alleles])
        a=g.set_index(['mut_pos','k','cell_type','allele']).reindex(ix)[['log2FC','DNA_mean']].values.reshape(201,3,2,4,2)
        scores=a[...,0];depth=a[...,1]
        good=np.isfinite(scores).all((1,2,3))
        assert np.isfinite(depth[good]).all()
    else:
        aa=[100];genome=[int(p.pos1.iloc[0])]
        assert np.array_equal(np.flatnonzero(seqs[0]!=seqs[1])+1,[100])
        ix=pd.MultiIndex.from_product([np.arange(201)-100,range(1,4),cells])
        a=sa[e].set_index(['offset','k','cell_type']).reindex(ix)[['R','A','depth']].values.reshape(201,3,2,3)
        scores=a[...,:2];depth=a[...,2]
        good=np.isfinite(scores).all((1,2,3))
    for j,anchor in enumerate(aa):
        pairs=[[(0,1),(2,3)],[(0,2),(1,3)]][j] if isdual else [(0,1)]
        gs=np.stack([scores[...,z]-scores[...,x] for x,z in pairs],axis=-1) # pos,k,cell,cond
        if isdual:
            dep=np.stack([np.log2(1+(depth[...,z]+depth[...,x])/2) for x,z in pairs],-1)
        else:dep=depth[...,None]
        hits=[]
        for x,z in pairs:
            h=np.zeros(201,int)
            for _,l,r,*_ in pwm.hits(seqs[[x,z]],ps):h[l+1:r+1]+=1
            hits.append(h)
        yield anchor,aa[1-j] if isdual else None,genome[j],gs,good,dep,seqs,np.stack(hits),act,pairs
@lru_cache(None)
def plan(r):
    pairs=np.array(list(it.combinations(range(r),2)))
    dis=np.array([(i,j) for i,j in it.combinations(range(len(pairs)),2) if len(set(pairs[i])&set(pairs[j]))==0])
    return pairs,dis
def agreement(t,r):
    # t: distance, class, cell, background. Independent class enumeration permits exact factorization.
    pairs,dis=plan(r)
    if r==3:
        z=np.sign(t).mean(1)
        return 50+50*(z[pairs[:,0]]*z[pairs[:,1]]).mean(0)
    z=np.sign(t[pairs[:,0],:,None]+t[pairs[:,1],None,:]).mean((1,2))
    return 50+50*(z[dis[:,0]]*z[dis[:,1]]).mean(0)
def controls(valid):
    return [d for d in C[1:] if valid.get(d,False) and valid.get(-d,False)]
def windows():
    records=[];meta=[];flow=[];rad=[];fine=[];ann=[]
    okmap=cover.set_index(['element_id','offset'])
    for typ,parents in [('single',inc),('dual',sorted(da))]:
        for e in parents:
            for a,other,genome,G,good,depth,s,h,act,pairs in build(e,typ=='dual'):
                cache={};dualflag=other is not None
                def fetch(c,r):
                    if (c,r) in cache:return cache[c,r]
                    d=c-a;ds=np.arange(1,r+1);l=c-ds;u=c+ds
                    inside=(l>=1)&(u<=200)
                    v=inside.copy();v[inside]=good[l[inside]]&good[u[inside]]
                    reason='ok'
                    if not inside.all():reason='edge'
                    elif d and abs(d)<=r:reason='touch_focal'
                    elif dualflag and abs(c-other)<=r:reason='touch_other'
                    elif not v.all():reason='incomplete'
                    x=dict(panel=typ,parent=e,anchor=a,other=other,center=c,offset=d,radius=r,distances=int(v.sum()),reason=reason,rate=np.nan)
                    cache[c,r]=x
                    if reason!='ok':return x
                    if not dualflag and r==5 and d in C and okmap.at[(e,d),'eligible']:
                        rate=np.array([win.at[(e,k,d),'rate'] for k in cells])[:,None]
                    else:rate=agreement(G[u]-G[l],r)
                    x.update(rate=rate.mean(),HepG2=rate[0].mean(),K562=rate[1].mean())
                    if r==5:
                        x.update(gc=np.isin(s[:,c-6:c+5],[1,2]).mean(),hits=h[:,c].mean(),loghits=np.log1p(h[:,c]).mean(),
                                 depth=depth[np.r_[l,u]].mean(),parent_activity=act.mean(),parent_gap=np.mean([np.mean(abs(act[:,z]-act[:,y])) for y,z in pairs]),
                                 left=c-1,right=200-c,from100=c-100,nearest_edge=min(c-1,200-c),dist100=abs(c-100))
                        if d in C and not dualflag:
                            row=okmap.loc[(e,d)]
                            assert abs(row.gc-x['gc'])<1e-9 and row.hits==x['hits']
                        if d in C and dualflag:
                            for j,cell in enumerate(cells):
                                for k in range(2):fine.append([e,a,c,d,cell,k,rate[j,k]])
                    return x
                for r in radii:
                    ww={d:fetch(a+d,r) for d in C}
                    ds=controls({d:x['reason']=='ok' for d,x in ww.items()})
                    used=ww[0]['reason']=='ok' and len(ds)>0
                    for d,x in ww.items():records.append({**x,'symmetric':d in ds or d==0,'included':used and (d==0 or d in ds)})
                    rad.append(dict(panel=typ,parent=e,anchor=a,radius=r,used=used,true=ww[0]['rate'],controls=','.join(map(str,ds)),n_pseudo=len(ds),
                                    delta=ww[0]['rate']-np.mean([ww[d]['rate'] for d in ds]) if used else np.nan))
                    if r!=5:continue
                    assert used
                    if dualflag:
                        old=dual[(dual.parent==e)&(dual.anchor==a)].iloc[0]
                        assert ds==ast.literal_eval(old.controls)[1:] and abs(rad[-1]['delta']-old.E20)<1e-8
                        assert bool(old.all_away)==all(abs(a+d-100)>5 for d in [0]+ds)
                    else:assert abs(rad[-1]['delta']-folds.loc[e,'E20'])<1e-8
                    meta.append(dict(panel=typ,parent=e,fold=None if dualflag else folds.loc[e,'fold'],anchor=a,other=other,chrom=e.split(':')[0],genomic_position=genome,
                                from100=a-100,left=a-1,right=200-a,anchor_gap=abs(a-other) if dualflag else None,full_distances=ww[0]['distances'],
                                pseudo_offsets=rad[-1]['controls'],n_pseudo=len(ds),untouched100=all(abs(a+d-100)>5 for d in [0]+ds)))
                for c in sorted(set(range(a%5 or 5,201,5))|{100,200-a,201-a}):
                    x=fetch(c,5)
                    flow.append({**x,'on_grid':(c-a)%5==0,'fixed100':c==100,'mirror100':c==200-a,'mirror100_5':c==201-a})
        print('Built',typ,'profiles',flush=True)
    save('anchor_center_manifest',meta);save('window_audit',records);save('spatial_profile',flow)
    save('dual_condition_scores',pd.DataFrame(fine,columns='parent anchor center offset cell condition rate'.split()))
    save('radius_elements',rad)
    return map(pd.DataFrame,(meta,records,rad,flow))
