#!/usr/bin/env python3
"""Frozen, descriptive TERT local replication (Kircher GSE126550). Python >=3.9, standard library."""
import argparse, collections as C, csv, hashlib, json, math, statistics as S, sys, tarfile
from pathlib import Path
from screen_kircher import Source, index, refseq, parse_assoc, mutation, note, abort, writer

# Fixed on coverage alone, before observing expression/efficacy values.
ANCHOR=(254,'G')
CENTERS=(239,254,269)
DISTANCES=(2,3,4,5)
XOR=2
PARTITIONS=(((2,3),(4,5)),((2,4),(3,5)),((2,5),(3,4)))
GROUPS=('TERT-GBM','TERT-GBM-SiGABPA','TERT-GBM-SiScramble','TERT-HEK')
PRIMARY_REPS=(1,2)
ALL_REPS=(1,2,3)
MIN_BARCODES=2
FLANK=20
SIGN_EPS=1e-12  # numerical tie tolerance only, NOT a statistical threshold

def gkey(gt, seq):
    return ';'.join(f'{p}:{seq[p-1]}>{a}' for p,a in gt) or 'WT'

def make_design(seq):
    if len(seq)<294 or seq[ANCHOR[0]-1]!='A':
        abort('Unexpected TERT FASTA: expected position 254=A and all fixed windows inside target')
    a=(ANCHOR,); genotypes={(),a}; slots=[]
    for c in CENTERS:
        for d in DISTANCES:
            for side,sign in (('L',-1),('R',1)):
                p=c+sign*d
                if p<=FLANK or p>len(seq)-FLANK or p==ANCHOR[0] or seq[p-1] not in 'ACGT':
                    abort('Invalid fixed slot coordinate/reference: '+str(p))
                j=mutation(seq,p,XOR)
                r=(j,); alt=tuple(sorted(a+(j,)))
                genotypes.update((r,alt))
                slots.append((c,d,side,j,r,alt))
    if len(genotypes)!=50 or len(slots)!=24:abort('Fixed design should have 50 distinct genotypes and 24 slots')
    return sorted(genotypes),slots

def read_counts(src,name,target):
    """Official sorted barcode/UMI/count file. Count unique positive, valid UMIs.
    Only target barcodes accumulated; barcode blocks checked for monotonic order."""
    out={}; qc=C.Counter(); prev=None; wanted=False; umis=set()
    with src.open(name) as f:
        for line in f:
            qc['lines']+=1
            fields=line.split()
            if len(fields)!=3:
                if qc['lines']==1 and fields and fields[0].lower() in (b'barcode',b'tag'):
                    qc['header']+=1;continue
                abort(f'{name}: malformed row {qc["lines"]}; expected barcode/UMI/read count')
            bc,umi,reads=fields
            if bc!=prev:
                if prev is not None and bc<prev:abort(f'{name}: unsorted barcode blocks; cannot deduplicate safely')
                if wanted and umis:out[prev]=len(umis)
                prev=bc;wanted=bc in target;umis.clear()
            if wanted:
                qc['target_rows']+=1
                try: positive=int(reads)>0
                except ValueError:abort(f'{name}: invalid read count at line {qc["lines"]}')
                if positive and umi and all(x in b'ACGT' for x in umi):
                    umis.add(umi)
                else:qc['invalid_target_rows']+=1
    if wanted and umis:out[prev]=len(umis)
    qc['target_barcodes_with_umi']=len(out);qc['target_unique_umis']=sum(out.values())
    return out,qc

def signsame(x,y):
    if abs(x)<=SIGN_EPS or abs(y)<=SIGN_EPS:return 0.5
    return float((x>0)==(y>0))

def part_means(t1,t2,partition):
    p,q=partition
    return S.mean(t1[d] for d in p),S.mean(t2[d] for d in q)

def score(t1,t2,c,part_w,group,method,analysis,label):
    """Score the three predetermined partitions. No p-value/pseudoreplication."""
    vals=[]
    for i,(p,q) in enumerate(PARTITIONS,1):
        x,y=part_means(t1,t2,(p,q));same=signsame(x,y);vals.append(same)
        part_w.writerow([group,method,analysis,label,c,i,','.join(map(str,p)),','.join(map(str,q)),x,y,same])
    return S.mean(vals)

def t_values(activity,slots):
    """G_j = f(A+j)-f(R+j), T = G_right-G_left; parent B cancels from T."""
    gs={}
    for c,d,side,j,r,alt in slots:gs[c,d,side]=activity[alt]-activity[r]
    return {c:{d:gs[c,d,'R']-gs[c,d,'L'] for d in DISTANCES} for c in CENTERS}

def delta(scores):
    left,ctr,right=[scores[c] for c in CENTERS]
    return ctr-(left+right)/2

def group_report(group,method,acts,slots,part_w,score_w):
    """All complete repetitions; primary uses fixed 1/2 across all conditions.
    Use same replicates for all 50 genotypes, no cherry-picking.
    """
    t={r:t_values(a,slots) for r,a in acts.items()}
    results={}
    def emit(analysis,label,vals):
        left,ctr,right=[vals[c] for c in CENTERS]
        eff=delta(vals)*100
        score_w.writerow([group,method,analysis,label,left,ctr,right,(left+right)/2,eff])
        results[(analysis,label)]=eff
    for r,tr in sorted(t.items()):
        vals={c:score(tr[c],tr[c],c,part_w,group,method,'within_rep',str(r)) for c in CENTERS}
        emit('within_rep',str(r),vals)
    def pooled(which,analysis):
        label=','.join(map(str,which))
        if not which or any(r not in t for r in which):return
        mean_t={c:{d:S.mean(t[r][c][d] for r in which) for d in DISTANCES} for c in CENTERS}
        vals={c:score(mean_t[c],mean_t[c],c,part_w,group,method,analysis,label) for c in CENTERS}
        emit(analysis,label,vals)
    pooled(PRIMARY_REPS,'primary_mean_T')
    if len(t)>=2:pooled(tuple(sorted(t)),'sensitivity_all_complete_mean_T')
    # Cross-replicate analysis: every ordered pair of complete replicates, preserve same panels/centers.
    cross={}
    for r1 in sorted(t):
        for r2 in sorted(t):
            if r1==r2:continue
            label=f'{r1}->{r2}'
            vals={c:score(t[r1][c],t[r2][c],c,part_w,group,method,'cross_rep_ordered',label) for c in CENTERS}
            cross[r1,r2]=vals;emit('cross_rep_ordered',label,vals)
    primary_pairs=[(1,2),(2,1)]
    if all(x in cross for x in primary_pairs):
        emit('primary_cross_rep_avg','1<->2',{c:S.mean(cross[x][c] for x in primary_pairs) for c in CENTERS})
    if cross:emit('sensitivity_cross_all_avg','all_complete_ordered',{c:S.mean(v[c] for v in cross.values()) for c in CENTERS})
    return results

def run(input_,out_):
    out=Path(out_)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):abort('Output directory must be new or empty')
    out.mkdir(parents=True,exist_ok=True)
    src=Source(input_); handles=[]
    def table(n,cols):
        f,w=writer(out/n,cols);handles.append(f);return w
    try:
        libs,groups,bad=index(src,{})
        d=libs.get('TERT',{})
        if 'fa' not in d or 'variants.txt' not in d:abort('TERT FASTA or map missing')
        seq=refseq(src,d['fa'])
        gts,slots=make_design(seq)
        config={'experiment':'32B-1_TERT_local','input':str(input_),'anchor_pos':254,'ref':'A','alt':'G',
                'selection':'coverage-selected, before effect; not clinically predeclared or independent multi-element confirmation',
                'centers':CENTERS,'distances':DISTANCES,'xor':XOR,'partitions':PARTITIONS,'groups':GROUPS,
                'primary_reps':PRIMARY_REPS,'all_reps':ALL_REPS,'min_paired_barcodes':MIN_BARCODES,
                'fixed_interpretation':'GBM and HEK are unperturbed baseline cases. Both positive pooled primary deltas and nonnegative cross-repeat deltas = concordant descriptive baseline support; otherwise report mixed/negative/undetermined. Both perturbed/control conditions reported separately.',
                'min_unique_umi_each':1,'flank':FLANK,'sign_numerical_tie_eps':SIGN_EPS,
                'primary_activity':'log2(sum paired RNA unique UMI / sum paired DNA unique UMI); no pseudocount; within-replicate global normalization factor cancels in G, T',
                'sensitivity_activity':'median per-paired-barcode log2(RNA/DNA)',
                'no_inference':'single coverage-selected element; dependent panels/replicates; no independent n, p-value, or population CI',
                'source_fasta':d['fa'],'source_association':d['variants.txt'],
                'fasta_seq_sha256':hashlib.sha256(seq.encode()).hexdigest(),
                'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
        (out/'frozen_run_config.json').write_text(json.dumps(config,indent=2,ensure_ascii=False),encoding='utf-8')
        bc,ids,genos,totals,aq=parse_assoc(src,d['variants.txt'],'TERT',seq,FLANK)
        missing=[gkey(g,seq) for g in gts if g not in ids or totals[ids[g]]<MIN_BARCODES]
        if missing:abort('Missing fixed association genotype(s): '+', '.join(missing))
        needed={ids[g]:g for g in gts}
        target={b:needed[i] for b,i in bc.items() if i in needed}
        del bc,ids,genos,totals
        note(f'Frozen design: {len(gts)} genotypes, {len(target):,} association barcodes')
        design_w=table('design_slots.tsv',['center','distance','side','position','ref','alt','xor','R_plus_j','A_plus_j'])
        for c,dist,side,j,r,alt in slots:
            design_w.writerow([c,dist,side,j[0],seq[j[0]-1],j[1],XOR,gkey(r,seq),gkey(alt,seq)])
        design_w=table('design_genotypes.tsv',['genotype','association_barcodes'])
        gcount=C.Counter(target.values())
        for g in gts:design_w.writerow([gkey(g,seq),gcount[g]])
        q_w=table('file_qc.tsv',['group','rep','file','metric','value'])
        for k,v in aq.items():q_w.writerow(['association','',d['variants.txt'],k,v])
        act_w=table('construct_activity.tsv',['group','rep','genotype','paired_barcodes','sum_DNA_unique_UMI','sum_RNA_unique_UMI','log2_ratio_sums','median_barcode_log2_ratio','status'])
        cov_w=table('replicate_coverage.tsv',['group','rep','available_of_50','complete','missing_genotypes'])
        bar_w=table('barcode_umi.tsv',['group','rep','genotype','barcode','DNA_unique_UMI','RNA_unique_UMI','paired'])
        gt_w=table('G_T_by_replicate.tsv',['group','rep','method','center','distance','left_position','right_position','G_left','G_right','T_right_minus_left','parent_B'])
        part_w=table('panel_scores.tsv',['group','method','analysis','rep_or_pair','center','partition','panel_A_distances','panel_B_distances','mean_T_A','mean_T_B','same_sign_score'])
        score_w=table('direction_summary.tsv',['group','method','analysis','rep_or_pair','pseudo_left_score','anchor_score','pseudo_right_score','pseudo_mean','anchor_minus_pseudo_pp'])
        report={};coverage={}
        for group in GROUPS:
            note('Processing '+group)
            files=groups.get(('TERT',group),{})
            if any((typ,r) not in files for typ in ('DNA','RNA') for r in ALL_REPS):
                abort('Missing fixed replicate/DNA/RNA file for '+group)
            methods={'ratio_sums':{},'median_barcode_ratio':{}}
            complete=[]
            for rep in ALL_REPS:
                raw={}
                for typ in ('DNA','RNA'):
                    fn=files[typ,rep];note('  '+fn)
                    vals,qc=read_counts(src,fn,target);raw[typ]=vals
                    for k,v in qc.items():q_w.writerow([group,rep,fn,k,v])
                paired=C.defaultdict(list)
                for b in sorted(raw['DNA'].keys()|raw['RNA'].keys()):
                    g=target[b]; dn=raw['DNA'].get(b,0);rn=raw['RNA'].get(b,0)
                    bar_w.writerow([group,rep,gkey(g,seq),b.decode(),dn,rn,int(dn>0 and rn>0)])
                    if dn>0 and rn>0:paired[g].append((dn,rn))
                ratios={};medians={};missing=[]
                for g in gts:
                    vals=paired[g]; num=len(vals);dn=sum(x for x,y in vals);rn=sum(y for x,y in vals)
                    if num>=MIN_BARCODES:
                        ratio=math.log2(rn/dn);median=S.median(math.log2(y/x) for x,y in vals)
                        ratios[g]=ratio;medians[g]=median;status='ok'
                    else:
                        ratio=median='';status='insufficient_paired_barcodes';missing.append(gkey(g,seq))
                    act_w.writerow([group,rep,gkey(g,seq),num,dn,rn,ratio,median,status])
                ok=not missing
                cov_w.writerow([group,rep,len(ratios),int(ok),'|'.join(missing)])
                # Report available construct summaries even if replicate not eligible for directional scores.
                if not ok:
                    note(f'  replicate {rep}: incomplete ({len(ratios)}/50), no direction score')
                else:
                    complete.append(rep)
                    methods['ratio_sums'][rep]=ratios;methods['median_barcode_ratio'][rep]=medians
                    for method,act in [('ratio_sums',ratios),('median_barcode_ratio',medians)]:
                        B=act[(ANCHOR,)]-act[()]
                        gs={(c,d,side):act[alt]-act[r] for c,d,side,j,r,alt in slots}
                        for c in CENTERS:
                            for dist in DISTANCES:
                                l=gs[c,dist,'L'];r=gs[c,dist,'R']
                                gt_w.writerow([group,rep,method,c,dist,c-dist,c+dist,l,r,r-l,B])
                for f in handles:f.flush()
            coverage[group]=complete
            report[group]={}
            for method,acts in methods.items():
                rep_scores=group_report(group,method,acts,slots,part_w,score_w)
                report[group][method]={f'{anal}|{label}':val for (anal,label),val in rep_scores.items()}
            note(f'  complete repeats={complete}')
        primary={group:report[group]['ratio_sums'].get('primary_mean_T|1,2') for group in GROUPS}
        cross={group:report[group]['ratio_sums'].get('primary_cross_rep_avg|1<->2') for group in GROUPS}
        contrast={}
        if primary['TERT-GBM-SiGABPA'] is not None and primary['TERT-GBM-SiScramble'] is not None:
            contrast['primary_SiGABPA_minus_SiScramble_pp']=primary['TERT-GBM-SiGABPA']-primary['TERT-GBM-SiScramble']
        base=('TERT-GBM','TERT-HEK')
        if any(primary[g] is None or cross[g] is None for g in base): outcome='undetermined_missing_primary'
        elif all(primary[g]>0 and cross[g]>=0 for g in base):outcome='concordant_descriptive_baseline_support'
        elif all(primary[g]<=0 for g in base):outcome='no_positive_primary_baseline_delta'
        else:outcome='mixed_baseline_or_cross_repeat_results'
        summary={'status':'completed','baseline_descriptive_outcome':outcome,'complete_reps':coverage,'primary_delta_pp':primary,'cross_repeat_delta_pp':cross,
                 'descriptive_intervention_contrast':contrast,'details':report,
                 'interpretation':'Positive delta = local directionally concordant case; zero/negative must be reported. No p-values or independent population inference. Four conditions share element and library; not independent replication units.'}
        (out/'summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding='utf-8')
        (out/'COMPLETE.txt').write_text('Local descriptive verification completed. Report all outcomes; no broad independent validation claim.\n',encoding='utf-8')
        note('DONE: '+str(out));note(json.dumps(primary,ensure_ascii=False))
    finally:
        for f in handles:f.close()
        src.close()

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input',required=True,help='Official uncompressed GSE126550_RAW.tar or extracted directory')
    ap.add_argument('--out',required=True,help='New empty results folder')
    a=ap.parse_args()
    try:run(a.input,a.out)
    except (ValueError,OSError,tarfile.TarError) as e:
        print('FAILED:',e,file=sys.stderr);sys.exit(2)
