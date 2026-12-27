#!/usr/bin/env python3
"""32B2 scoring core reused by 32B3 (split labels changed only). Python 3.9+."""
import argparse, csv, gzip, hashlib, json, math, statistics as S, itertools, zipfile, io
from pathlib import Path
from collections import defaultdict

GROUPS=('TERT-GBM','TERT-GBM-SiGABPA','TERT-GBM-SiScramble','TERT-HEK')
CENTERS=(239,254,269); DIST=(2,3,4,5); REPS=(1,2,3)
PARTS=(((2,3),(4,5)),((2,4),(3,5)),((2,5),(3,4)))
HALVES=('H1','H2'); MODES=('paired','union')
EPS=1e-12
def check(ok,msg):
    if not ok: raise ValueError(msg)
def hashfile(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
def get_inputs(p):
    p=Path(p)
    def read(n):
        if p.is_dir(): return (p/n).read_bytes()
        with zipfile.ZipFile(p) as z:
            names=[x for x in z.namelist() if x==n or x.endswith('/'+n)]
            check(len(names)==1,'Missing/ambiguous '+n)
            return z.read(names[0])
    def tab(n):return list(csv.DictReader(io.StringIO(read(n).decode('utf-8-sig')),delimiter='\t'))
    cfg=json.loads(read('frozen_run_config.json'))
    check(cfg['anchor_pos']==254 and cfg['ref']=='A' and cfg['alt']=='G' and tuple(cfg['centers'])==CENTERS and tuple(cfg['distances'])==DIST and cfg['xor']==2 and tuple(cfg['groups'])==GROUPS and tuple(cfg['primary_reps'])==(1,2) and tuple(cfg['all_reps'])==REPS and cfg['min_paired_barcodes']==2,'Unexpected frozen design')
    check(tuple((tuple(a),tuple(b)) for a,b in cfg['partitions'])==PARTS,'Partition mismatch')
    slots={}
    for r in tab('design_slots.tsv'):
        k=(int(r['center']),int(r['distance']),r['side'])
        check(k not in slots and k[0] in CENTERS and k[1] in DIST and k[2] in ('L','R'),'Invalid slot')
        check(int(r['position'])==k[0]+k[1]*(-1 if k[2]=='L' else 1) and int(r['xor'])==2 and ('ACGT'.index(r['ref'])^'ACGT'.index(r['alt']))==2,'Slot geometry mismatch')
        ref=r['position']+':'+r['ref']+'>'+r['alt']
        check(r['R_plus_j']==ref and set(r['A_plus_j'].split(';'))=={ref,'254:A>G'},'Unexpected genotype')
        slots[k]=(r['R_plus_j'],r['A_plus_j'])
    mut=sorted(set(itertools.chain.from_iterable(slots.values())))
    gen=sorted(mut+['WT','254:A>G'])
    check(len(slots)==24 and len(mut)==48 and len(gen)==50,'Not 50 fixed genotypes')
    expected={}
    for r in tab('construct_activity.tsv'):
        k=(r['group'],int(r['rep']),r['genotype'])
        check(k not in expected,'Duplicate summary observation')
        expected[k]=tuple(int(r[x]) for x in ('paired_barcodes','sum_DNA_unique_UMI','sum_RNA_unique_UMI'))
    check(set(expected)==set(itertools.product(GROUPS,REPS,gen)),'Wrong summary keys')
    return slots,mut,gen,expected,{n:hashlib.sha256(read(n)).hexdigest() for n in ('frozen_run_config.json','design_slots.tsv','construct_activity.tsv')}

def counts(stats,mode,h,g,r,x):
    v=stats[h,g,r,x]; return (v[4],v[5]) if mode=='paired' else (v[6],v[7])
def covered(stats,mode,h,g,r,x):
    v=stats[h,g,r,x]
    if mode=='paired': return v[1]>=(2 if h=='all' else 1)
    return min(v[6:8])>0
def sign(x):return 0 if abs(x)<=EPS else (1 if x>0 else -1)
def score(a,b):
    return {c:S.mean(50+50*sign(S.mean(a[c][d] for d in p))*sign(S.mean(b[c][d] for d in q)) for p,q in PARTS) for c in CENTERS}
def average(*scores):return {c:S.mean(s[c] for s in scores) for c in CENTERS}
def reciprocal(a,b):return average(score(a,b),score(b,a))
def rounded(v):return round(v,10)
def pp(s):
    p=(s[239]+s[269])/2
    return [rounded(x) for x in (s[239],s[254],s[269],p,s[254]-p)]
def tval(stats,slots,mut,gen,mode,h,g,universe,reps):
    # Experiment30 norm(): DNA and RNA separately, mean library totals over universe.
    scales={}
    for k in (0,1):
        totals={r:sum(counts(stats,mode,h,g,r,x)[k] for x in mut) for r in universe}
        check(min(totals.values())>0,'Zero library total')
        for r in universe:scales[r,k]=S.mean(totals.values())/totals[r]
    act={}
    for x in gen:
        dn,rna=[S.mean(counts(stats,mode,h,g,r,x)[k]*scales[r,k] for r in reps) for k in (0,1)]
        act[x]=math.log2((rna+0.5)/(dn+0.5))
    G={k:act[a]-act[r] for k,(r,a) in slots.items()}
    T={c:{d:G[c,d,'R']-G[c,d,'L'] for d in DIST} for c in CENTERS}
    return T,scales,G

def table(out,n,header):
    f=open(out/n,'w',encoding='utf-8',newline=''); w=csv.writer(f,delimiter='\t',lineterminator='\n');w.writerow(header);return f,w

def analyze(stats,slots,mut,gen,expected,out):
    files=[]
    def new(n,h):
        f,w=table(out,n,h);files.append(f);return w
    cw=new('barcode_coverage.tsv',['group','rep','half','genotype','observed','paired','DNA_positive','RNA_positive','paired_DNA','paired_RNA','union_DNA','union_RNA','paired_eligible','union_eligible'])
    sw=new('coverage_summary.tsv',['group','rep','half','mode','eligible_of_50','eligible_of_48_mutants','missing_genotypes'])
    dw=new('direction_summary.tsv',['group','mode','universe','analysis','split','status','left_pp','anchor_pp','right_pp','pseudo_pp','delta_pp','reason'])
    tw=new('G_T.tsv',['group','mode','half','universe','reps','center','distance','G_left','G_right','T'])
    nw=new('normalization.tsv',['group','mode','half','universe','reps','rep','type','factor'])
    pw=new('panel_scores.tsv',['group','mode','universe','analysis','split','assignment','center','partition','mean_A','mean_B','score_pp'])
    def rr(rs):return ','.join(map(str,rs))
    def missing(mode,h,g,r):return [x for x in gen if not covered(stats,mode,h,g,r,x)]
    for g,r,h in itertools.product(GROUPS,REPS,('all','H1','H2')):
        for x in gen:
            cw.writerow([g,r,h,x,*stats[h,g,r,x],int(covered(stats,'paired',h,g,r,x)),int(covered(stats,'union',h,g,r,x))])
        for mode in MODES:
            m=missing(mode,h,g,r);sw.writerow([g,r,h,mode,50-len(m),48-len(set(m)&set(mut)),'|'.join(m)])
    results={}
    try:
        for g in GROUPS:
            results[g]={}
            original_complete=tuple(r for r in REPS if all(expected[g,r,x][0]>=2 and min(expected[g,r,x][1:])>0 for x in gen))
            for mode in MODES:
                cache={}; result={};results[g][mode]=result
                def get(h,u,rs):
                    k=(h,u,rs)
                    if k not in cache:
                        T,ss,G=tval(stats,slots,mut,gen,mode,h,g,u,rs);cache[k]=T
                        for (r,i),v in ss.items():nw.writerow([g,mode,h,rr(u),rr(rs),r,('DNA','RNA')[i],v])
                        for c,d in itertools.product(CENTERS,DIST):tw.writerow([g,mode,h,rr(u),rr(rs),c,d,G[c,d,'L'],G[c,d,'R'],T[c][d]])
                    return cache[k]
                def emit(label,kind,split,s=None,reason=''):
                    vals=['']*5 if s is None else pp(s)
                    dw.writerow([g,mode,label,kind,split,'not_evaluable' if s is None else 'evaluated',*vals,reason])
                    return None if s is None else vals[-1]
                def okay(h,u):return all(not missing(mode,h,g,r) for r in u)
                def reason(hs,u):return ';'.join(f'{h}:r{r}:{50-len(missing(mode,h,g,r))}/50' for h in hs for r in u if missing(mode,h,g,r))
                def panel(a,b,label,kind,split,assignment,rec=True):
                    for A,B,name in ((a,b,assignment), (b,a,assignment+'_swap')) if rec else ((a,b,assignment),):
                        for c,(i,(p,q)) in itertools.product(CENTERS,enumerate(PARTS,1)):
                            ma=S.mean(A[c][d] for d in p);mb=S.mean(B[c][d] for d in q)
                            pw.writerow([g,mode,label,kind,split,name,c,i,ma,mb,50+50*sign(ma)*sign(mb)])
                    return reciprocal(a,b) if rec else score(a,b)
                for label,u in [('fixed12',(1,2)),('all_32B1_complete',original_complete)]:
                    rres={};result[label]=rres
                    if len(u)<2 or not set(u)<=set(original_complete) or not okay('all',u):
                        why='Not 32B1 complete or full-count coverage: '+reason(('all',),u)
                        for kind in ('pooled','within_split_avg','cross_rep_avg','barcode_only','barcode_cross_avg'):
                            rres[kind]=emit(label,kind,rr(u),None,why)
                        continue
                    s=get('all',u,u);rres['pooled']=emit(label,'pooled',rr(u),panel(s,s,label,'pooled',rr(u),'all',False))
                    halves_ok=all(okay(h,u) for h in HALVES)
                    if halves_ok:
                        a,b=(get(h,u,u) for h in HALVES)
                        rres['barcode_only']=emit(label,'barcode_only',rr(u),panel(a,b,label,'barcode_only',rr(u),'H1_H2'))
                    else:rres['barcode_only']=emit(label,'barcode_only',rr(u),None,reason(HALVES,u))
                    within=[];cross=[];strict=[]
                    for i in u:
                        a=(i,);b=tuple(r for r in u if r!=i)
                        if len(u)==2 and i!=u[0]:continue
                        split=rr(a)+'|'+rr(b)
                        x,y=get('all',u,a),get('all',u,b)
                        w=average(panel(x,x,label,'within_split',split,'group1',False),panel(y,y,label,'within_split',split,'group2',False))
                        c=panel(x,y,label,'cross_rep',split,'all')
                        within.append(w);cross.append(c)
                        emit(label,'within_split',split,w);emit(label,'cross_rep',split,c)
                        if halves_ok:
                            z=average(*(panel(get(h,u,a),get(k,u,b),label,'barcode_cross',split,h+'_'+k) for h,k in (('H1','H2'),('H2','H1'))))
                            strict.append(z);emit(label,'barcode_cross',split,z)
                        else:emit(label,'barcode_cross',split,None,reason(HALVES,u))
                    rres['within_split_avg']=emit(label,'within_split_avg',rr(u),average(*within))
                    rres['cross_rep_avg']=emit(label,'cross_rep_avg',rr(u),average(*cross))
                    rres['barcode_cross_avg']=emit(label,'barcode_cross_avg',rr(u),average(*strict) if strict else None,'' if strict else reason(HALVES,u))
                print(g,mode,'fixed12:',result['fixed12'],flush=True)
    finally:
        for f in files:f.close()
    return results

