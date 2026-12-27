"""Reconcile OL50 tables, preserve frozen study inputs. No 32B fitting."""
from pathlib import Path
import sys, io, json, hashlib, itertools as it, shutil, platform, datetime, tempfile, subprocess, os
import numpy as np, pandas as pd
P=Path(__file__).resolve().parent
R=P.parent
F=R/'experiment19_22'; H=R/'experiment29_31'; O=R/'discover_results'; D=R/'data_satmut'
C=np.array([0,-15,15,-30,30,-45,45])
cells=['HEPG2','K562']
def js(f):return json.loads(f.read_text(encoding='utf8'))
def dump(f,x):f.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf8')
def save(k,x):
    pd.DataFrame(x).to_csv(P/(k+'.tsv'),sep='\t',index=False,float_format='%.12g',lineterminator='\n')
def sha(f):
    with f.open('rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()
def git_snapshot():
    files=sorted([*P.glob('*.py'),*P.glob('*.yaml')])
    ident={p.name:sha(p) for p in files}
    if (P/'freeze.json').exists() and js(P/'freeze.json')['files']==ident:
        assert sha(P/'source.bundle')==js(P/'freeze.json')['bundle']
        return
    with tempfile.TemporaryDirectory() as d:
        def git(*args):return subprocess.check_output(['git','-c','core.autocrlf=false','-c','user.name=Local protocol snapshot','-c','user.email=snapshot@localhost','-c','commit.gpgsign=false',*args],cwd=d,text=True).strip()
        git('init','-q','-b','snapshot')
        for p in files:shutil.copyfile(p,Path(d)/p.name)
        git('add','--all');git('commit','-qm','V2.0 OL50 32A audit and 32C design freeze')
        commit=git('rev-parse','HEAD')
        git('bundle','create','audit.bundle','--all')
        if (P/'freeze.json').exists():
            prev=js(P/'freeze.json')['commit'][:10]
            for name in ['freeze.json','source.bundle']:shutil.copy2(P/name,P/(prev+'_'+name))
        shutil.copyfile(Path(d)/'audit.bundle',P/'source.bundle')
    dump(P/'freeze.json',dict(commit=commit,files=ident,bundle=sha(P/'source.bundle'),time=datetime.datetime.now().astimezone().isoformat(),python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__))
def inputs():
    expected=js(F/'manifest.json')['files']
    expected.update(js(F/'prepared.json')['inputs'])
    for d,filename in [('experiment23_28','results_manifest.json'),('experiment29_31','manifest.json')]:
        for k,v in js(R/d/filename).items():
            if k.endswith('.py') or k in ['primary.tsv','checks.json','elements.tsv','replication_elements.tsv','mapping.json','replication.tsv','crosswalk.tsv','split_detail.tsv','results29.tsv','split_cov.tsv'] or '_counts.' in k:expected[d+'/'+k]=v
    b=R/'Kircher2019_GSE126550_data'
    extra=[F/'manifest.json',H/'manifest.json',R/'experiment23_28/results_manifest.json',*b.glob('*.zip'),*b.glob('*/run_config.json'),b/'32B1_TERT/frozen_run_config.json',*next(R.glob('PLOS*')).glob('[123]*.docx')]
    files=[R/k for k in expected if k.startswith(('data_satmut/','discover_results/','experiment19_22/','experiment23_28/','experiment29_31/')) and (R/k).suffix not in ['.png','.md','.zip']]
    hashes={k.relative_to(R).as_posix():sha(k) for k in files+extra}
    dump(P/'input_sha256.json',hashes)
    wrong=[k for k,v in hashes.items() if k in expected and v!=expected[k]]
    assert not wrong,wrong
    for k in ['ENCFF526SMM','ENCFF769XOF']:
        meta=js(H/(k+'_counts.json'))
        assert meta['output']==hashes['experiment29_31/'+k+'_counts.tsv.gz'] and meta['code']==hashes['experiment29_31/aggregate.py'] and meta['dna_match']==1 and meta['miss']==0
    shutil.copyfile(b/'32B1_TERT/frozen_run_config.json',P/'32B1_frozen_run_config.json')
    shutil.copyfile(P/'protocol_v1.yaml',P/'frozen_protocol.yaml')
    return hashes
def read(f,cols=None):
    return pd.read_csv(f,sep='\t',usecols=cols.split() if cols else None)
def rawcheck():
    pair=read(O/'paired_background_dataset.tsv','element_id pair_id cell_type sequence_R sequence_A R_id A_id anchor_pos anchor_ref anchor_alt mut_ref mut_pos mut_base')
    d=pair.merge(read(O/'group_fold_assignment.tsv'),on=['element_id','pair_id','cell_type'],validate='1:1')
    assert len(d)==len(pair)==136052 and d.element_id.nunique()==114 and d.anchor_pos.eq(100).all()
    assert d.element_id.eq(d.group_id).all() and d.groupby('element_id').fold_id.nunique().max()==1
    code=dict(zip('ACGT',range(4)))
    d['offset']=d.mut_pos-100;d['k']=d.mut_ref.map(code)^d.mut_base.map(code)
    key=['element_id','cell_type','offset','k']
    assert d.k.between(1,3).all() and (d.offset!=0).all() and not d.duplicated(key).any()
    act=read(F/'activities.tsv.gz','element_id cell_type offset k R A').set_index(key)
    assert act.index.is_unique and len(act)==len(d)
    act=act.loc[pd.MultiIndex.from_frame(d[key])]
    parents=d.groupby('element_id')[['sequence_R','sequence_A']].nunique()
    assert (parents==1).all().all()
    seq=read(D/'satmut_sequences.txt.gz','final_id sequence').drop_duplicates()
    assert seq.final_id.is_unique
    seq=dict(zip(seq.final_id,seq.sequence))
    raw=read(D/'satmut.txt.gz','ID cell_type allele sat_ref_parent oligomut mut_pos mut_base log2FC')
    raw=raw[raw.sat_ref_parent.isin(parents.index)].set_index(['cell_type','ID'])
    assert raw.index.is_unique
    for b in 'RA':
        ids=d[b+'_id'];r=raw.loc[pd.MultiIndex.from_arrays([d.cell_type,ids])]
        assert (r.sat_ref_parent.values==d.element_id.values).all() and r.allele.eq(b).all() and (r.mut_pos.values==d.mut_pos.values).all() and (r.mut_base.values==d.mut_base.values).all()
        assert np.allclose(act[b],r.log2FC,atol=1e-10,rtol=0)
        d[b]=act[b].values
        for ident,s,i,ref,alt in zip(ids,d['sequence_'+b],d.mut_pos,d.mut_ref,d.mut_base):
            assert len(s)==200 and s[i-1]==ref and seq[ident]==s[:i-1]+alt+s[i:],ident
    for r in d.drop_duplicates('element_id').itertuples():
        assert [i for i,(a,b) in enumerate(zip(r.sequence_R,r.sequence_A)) if a!=b]==[99]
        assert r.sequence_R[99]==r.anchor_ref and r.sequence_A[99]==r.anchor_alt
    parent_seq=d.drop_duplicates('element_id').set_index('element_id')
    for (_,ident),r in raw[raw.oligomut=='m0'].iterrows():
        assert seq[ident]==parent_seq.at[r.sat_ref_parent,'sequence_'+r.allele]
    allkeys=pd.MultiIndex.from_product([parents.index,cells,[i for i in range(-99,101) if i],[1,2,3]],names=key)
    holes=allkeys.difference(act.index).to_frame(index=False)
    holes['reason']='no common paired row';save('missing_pairs',holes)
    save('xor_classes',[dict(ref=a,alt=b,k=code[a]^code[b]) for a,b in it.permutations(code,2)])
    v=read(F/'coverage.tsv')
    f=d.groupby('element_id').fold_id.first()
    assert (v.element_id.map(f)==v.fold).all()
    print('raw pairs verified:',len(d),'unobserved:',len(holes),flush=True)
    # Save a small, checked working subset for gate/recovery. Counts stay in their original caches.
    l=d[d.offset.isin((C[:,None]+np.r_[-5:0,1:6]).ravel())].copy()
    l['G']=l.A-l.R
    l.drop(columns=['sequence_R','sequence_A','group_id']).to_csv(P/'local_pairs.tsv.gz',index=False,sep='\t',compression={'method':'gzip','mtime':0})
    return l
def prepare():
    git_snapshot()
    data=inputs()
    cache=P/'local_pairs.tsv.gz';stamp=P/'raw_check.json'
    if stamp.exists() and cache.exists() and js(stamp)==dict(inputs=data,cache=sha(cache),script=sha(Path(__file__))):
        return read(cache)
    q=rawcheck()
    dump(stamp,dict(inputs=data,cache=sha(cache),script=sha(Path(__file__))))
    return q
if __name__=='__main__':prepare()
