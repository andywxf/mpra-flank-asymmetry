#!/usr/bin/env python3
"""32B3: deterministic within-genotype barcode balancing, no activity-based selection."""
import argparse,csv,gzip,json,hashlib,itertools
from pathlib import Path
from collections import defaultdict
import scoring_core as C

# One frozen ordering; no random seed search. H1/H2 labels are exchangeable.
SALT='Kircher2019-TERT-32B3-coverage-v1'
def rank(genotype,barcode):
    return (hashlib.sha256((SALT+'|'+genotype+'|'+barcode).encode()).digest(),barcode)

def split_genotype(genotype, masks, nbits):
    """Balance identical paired-coverage patterns, then exact search over leftover
    assignments using only binary presence; enforce total half sizes differ <=1.
    Both halves are assigned globally, never per replicate or condition."""
    by=defaultdict(list)
    for b,m in masks.items():by[m].append(b)
    assigned={}; remaining=[]; have=[0,0]; sizes=[0,0]
    for m,bs in sorted(by.items()):
        bs.sort(key=lambda b:rank(genotype,b))
        for i in range(0,len(bs)-1,2):
            for h,b in enumerate(bs[i:i+2]):
                assigned[b]=h;have[h]|=m;sizes[h]+=1
        if len(bs)%2:remaining.append(bs[-1])
    remaining.sort(key=lambda b:rank(genotype,b))
    target=(1<<nbits)-1
    # With even total, exact equality; odd total allows H1 or H2 larger by one.
    cap=(len(masks)+1)//2
    # Constraints with paired coverage <2 in the input cannot be satisfied.
    avail=0
    for i in range(nbits):
        if sum(bool(m&(1<<i)) for m in masks.values())>=2:avail|=1<<i
    # Search for coverage in all feasible-by-count source records simultaneously.
    # Each recursion satisfies one unmet bit, so depth <= 2*nbits.
    # No outcomes, DNA/RNA magnitudes, G or T are provided to this function.
    rem_masks=[masks[b] for b in remaining]
    allrem=(1<<len(remaining))-1
    failed=set();visited=0
    def dfs(rem, a, b, na, nb):
        nonlocal visited
        state=(rem,a&avail,b&avail,na,nb)
        if state in failed:return None
        visited+=1
        if na>cap or nb>cap:return None
        if (a&avail)==avail and (b&avail)==avail:return {}
        needs=[]
        for h,v in ((0,a),(1,b)):
            missing=avail&~v
            while missing:
                bit=missing & -missing;missing^=bit
                opts=[i for i,m in enumerate(rem_masks) if rem&(1<<i) and m&bit]
                if not opts or (na if h==0 else nb)>=cap:
                    failed.add(state);return None
                needs.append((len(opts),h,bit,opts))
        _,h,_,opts=min(needs,key=lambda x:x[:3])
        for i in opts: # already hash-ordered, no effect values
            m=rem_masks[i]
            sol=dfs(rem^(1<<i),a|m if h==0 else a,b|m if h==1 else b,na+(h==0),nb+(h==1))
            if sol is not None:sol[i]=h;return sol
        failed.add(state);return None
    sol=dfs(allrem,have[0],have[1],sizes[0],sizes[1])
    feasible=sol is not None
    if sol is None:sol={} # fixed balanced fallback; unresolved coverage remains visible
    for i,h in sol.items():assigned[remaining[i]]=h;sizes[h]+=1
    for i,b in enumerate(remaining):
        if i in sol:continue
        h=0 if sizes[0]<=sizes[1] else 1
        assigned[b]=h;sizes[h]+=1
    C.check(len(assigned)==len(masks) and abs(sizes[0]-sizes[1])<=1,'Split balance failed')
    covered=[0,0]
    for b,h in assigned.items():covered[h]|=masks[b]
    both=covered[0]&covered[1]
    C.check(not feasible or both&avail==avail,'Coverage solver inconsistency')
    return assigned,dict(n_H1=sizes[0],n_H2=sizes[1],n_required=nbits,n_source_possible=avail.bit_count() if hasattr(int,'bit_count') else bin(avail).count('1'),n_covered_both=bin(both&target).count('1'),coverage_solver='coverage_matched' if feasible else 'balanced_fallback',search_nodes=visited,missing_indices=[i for i in range(nbits) if not both&(1<<i)])

def read_barcode(path,expected):
    # Paired presence determines assignment, numeric counts held only for aggregation.
    data={}; mapping={}; flat=defaultdict(lambda:[0]*8)
    op=gzip.open if str(path).lower().endswith('.gz') else open
    with op(path,'rt',encoding='utf-8-sig',newline='') as f:
        reader=csv.DictReader(f,delimiter='\t')
        C.check(set(('group','rep','genotype','barcode','DNA_unique_UMI','RNA_unique_UMI','paired'))<=set(reader.fieldnames or []),'Unexpected barcode columns')
        for i,r in enumerate(reader,1):
            k=(r['group'],int(r['rep']),r['genotype']);b=r['barcode']
            C.check(k in expected and b,'Unexpected barcode observation')
            key=(k[0],k[1],b)
            C.check(key not in data,'Duplicate barcode observation: '+str(key))
            C.check(mapping.setdefault(b,k[2])==k[2],'Inconsistent genotype mapping: '+b)
            d,a=int(r['DNA_unique_UMI']),int(r['RNA_unique_UMI']);paired=int(d>0 and a>0)
            C.check(min(d,a)>=0 and d+a>0 and int(r['paired'])==paired,'Invalid UMI/paired value')
            vals=(1,paired,int(d>0),int(a>0),d*paired,a*paired,d,a)
            data[key]=vals
            v=flat[('all',)+k]
            for j,x in enumerate(vals):v[j]+=x
            if i%200000==0:print('Read barcode rows:',i,flush=True)
    for k,v in expected.items():
        x=flat[('all',)+k]
        C.check((x[1],x[4],x[5])==v,'32B1 paired summary mismatch at '+str(k))
    C.check({k[:2] for k in data}==set(itertools.product(C.GROUPS,C.REPS)),'Missing group/rep')
    return data,mapping,flat

def build_split(data,mapping,stats,expected,gen,out):
    # Required coverage universe is exactly the original 32B1 complete repeats.
    # Exclude originally incomplete repeats only from solver constraints, not counts.
    req=[(g,r) for g,r in itertools.product(C.GROUPS,C.REPS) if all(expected[g,r,x][0]>=2 and min(expected[g,r,x][1:])>0 for x in gen)]
    idx={k:i for i,k in enumerate(req)}
    maps=defaultdict(dict)
    for b,x in mapping.items():maps[x][b]=0
    for (g,r,b),v in data.items():
        if (g,r) in idx and v[1]:maps[mapping[b]][b]|=1<<idx[g,r]
    assignments={}; qc=[]
    f,w=C.table(out,'barcode_assignment.tsv',['genotype','barcode','half','paired_coverage_required'])
    try:
        for x in gen:
            a,info=split_genotype(x,maps[x],len(req))
            for b,h in a.items():
                C.check(b not in assignments,'Shared barcode across genotype')
                assignments[b]='H'+str(h+1)
            for b in sorted(a):
                w.writerow([x,b,assignments[b],';'.join(f'{g}:r{r}' for i,(g,r) in enumerate(req) if maps[x][b]&(1<<i))])
            info['genotype']=x
            info['missing_required']=['%s:r%s'%req[i] for i in info.pop('missing_indices')]
            qc.append(info)
    finally:f.close()
    for (g,r,b),v in data.items():
        k=(assignments[b],g,r,mapping[b]);a=stats[k]
        for j,x in enumerate(v):a[j]+=x
    for k in expected:
        C.check(all(stats[('H1',)+k][i]+stats[('H2',)+k][i]==stats[('all',)+k][i] for i in range(8)),'Half sum conservation failed')
    f,w=C.table(out,'assignment_qc.tsv',['genotype','n_H1','n_H2','n_required','n_source_possible','n_covered_both','coverage_solver','search_nodes','missing_required'])
    try:
        for q in qc:w.writerow([q['genotype'],q['n_H1'],q['n_H2'],q['n_required'],q['n_source_possible'],q['n_covered_both'],q['coverage_solver'],q['search_nodes'],';'.join(q['missing_required'])])
    finally:f.close()
    return req,assignments,qc

def validate_reference(ref,hashes,rows,unique):
    for k,v in hashes.items():C.check(ref['input_sha256'].get(k)==v,'Input hash differs from original 32B2: '+k)
    C.check(ref['barcode_rows']==rows and ref['unique_barcodes']==unique and ref['paired_summary_matched'],'32B2 reference tally mismatch')
def compare_reference(ref,report):
    for g,m,u in itertools.product(C.GROUPS,C.MODES,('fixed12','all_32B1_complete')):
        for k in ('pooled','within_split_avg','cross_rep_avg'):
            a=ref['results'][g][m][u][k];b=report[g][m][u][k]
            C.check((a is None and b is None) or (a is not None and b is not None and abs(a-b)<1e-8),'Unsplit score differs from 32B2: '+str((g,m,u,k,a,b)))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--summary',required=True,help='Original 32B1 summary.zip or extracted directory')
    p.add_argument('--barcode-umi',required=True,help='Original 32B1 barcode_umi.tsv or .tsv.gz')
    p.add_argument('--out',required=True); a=p.parse_args()
    out=Path(a.out);C.check(not out.exists() or not any(out.iterdir()),'Output directory must be new or empty')
    ref=json.loads(Path(__file__).with_name('32B2_reference.json').read_text(encoding='utf-8'))
    slots,mut,gen,expected,hashes=C.get_inputs(a.summary)
    # For gzip, hash decompressed bytes to match original uncompressed TSV fingerprint.
    if str(a.barcode_umi).lower().endswith('.gz'):
        h=hashlib.sha256()
        with gzip.open(a.barcode_umi,'rb') as f:
            for b in iter(lambda:f.read(1048576),b''):h.update(b)
        hashes['barcode_umi']=h.hexdigest()
    else:hashes['barcode_umi']=C.hashfile(a.barcode_umi)
    for k,v in hashes.items():C.check(ref['input_sha256'].get(k)==v,'Input hash differs from original 32B2: '+k)
    data,mapping,stats=read_barcode(a.barcode_umi,expected)
    validate_reference(ref,hashes,len(data),len(mapping))
    out.mkdir(parents=True,exist_ok=True)
    req,assignment,qc=build_split(data,mapping,stats,expected,gen,out)
    del data,mapping
    report=C.analyze(stats,slots,mut,gen,expected,out)
    compare_reference(ref,report)
    info={'experiment':'32B3','role':'post-32B2 coverage-adapted sensitivity; frozen 32B1 and 32B2 results unchanged','method':'One global within-genotype balanced split, based on binary paired presence and fixed SHA256 ordering; no activity-based decisions; H1/H2 differ by at most one observed barcode per genotype','salt':SALT,'required_group_reps':req,'input_sha256':dict(hashes,script=C.hashfile(__file__),scoring_core=C.hashfile(C.__file__),reference=C.hashfile(Path(__file__).with_name('32B2_reference.json'))),'barcode_rows':ref['barcode_rows'],'unique_barcodes':len(assignment),'paired_summary_matched':True,'barcode_conservation_verified':True,'unsplit_32B2_scores_matched':True,'assignment_sha256':C.hashfile(out/'barcode_assignment.tsv'),'assignment_qc':qc,'results':report,'limitations':'Single coverage-selected element; coverage-adapted split after previous outcome; only binary observation eligibility used; no claim of independent biological samples, p-values or population confidence intervals. Non-evaluable is not zero.'}
    (out/'summary.json').write_text(json.dumps(info,indent=2,ensure_ascii=False),encoding='utf-8')
    (out/'COMPLETE.txt').write_text('32B3 complete; paired counts and unsplit 32B2 results verified; fixed global split.\n',encoding='utf-8')
if __name__=='__main__':main()
