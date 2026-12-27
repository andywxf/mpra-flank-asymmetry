#!/usr/bin/env python3
"""GSE126550 / Kircher 2019 coverage-only screening. Python >=3.9; standard library."""
import argparse, collections as C, csv, gzip, json, re, sys, tarfile, time
from pathlib import Path
from contextlib import contextmanager
from array import array

LIB_RE = re.compile(r'^(GSM\d+)_(.+)\.(fa|variants\.txt)\.gz$')
COUNT_RE = re.compile(r'^(GSM\d+)_(.+)-(DNA|RNA)-(\d+)\.tsv\.gz$', re.I)
SNV = re.compile(rb'^([^:]+):(\d+):([ACGT])>([ACGT])$')
BASES = 'ACGT'
OFFSETS = (0,-15,15,-30,30,-45,45)

def note(msg): print(msg, flush=True)
def abort(msg): raise ValueError(msg)
def writer(path, columns):
    f = open(path,'w',encoding='utf-8',newline='')
    w = csv.writer(f,delimiter='\t',lineterminator='\n'); w.writerow(columns)
    return f,w

class Source:
    """Read gzip members in-place; no unsafe TAR extraction."""
    def __init__(self,p):
        self.p=Path(p); self.tar=None; self.files={}
        if self.p.is_dir():
            for x in self.p.rglob('*.gz'):
                if x.is_file(): self.add(x.name,x)
        else:
            self.tar=tarfile.open(self.p,'r:')  # Official uncompressed .tar
            for x in self.tar:
                if x.isfile() and x.name.endswith('.gz'): self.add(Path(x.name).name,x)
    def add(self,n,x):
        if n in self.files: abort('Duplicate input basename: '+n)
        self.files[n]=x
    @contextmanager
    def open(self,n):
        if not self.tar:
            with gzip.open(self.files[n],'rb') as f: yield f
        else:
            with self.tar.extractfile(self.files[n]) as raw:
                with gzip.GzipFile(fileobj=raw) as f: yield f
    def close(self):
        if self.tar:self.tar.close()

def load_tsv(path, columns):
    if not path: return []
    with open(path,encoding='utf-8-sig',newline='') as f:
        rd=csv.DictReader(f,delimiter='\t')
        if not set(columns)<=set(rd.fieldnames or []): abort(f'{path}: required columns {columns}')
        return list(rd)

def refseq(src,n):
    with src.open(n) as f:
        lines=[x.strip() for x in f if x.strip()]
    headers=[x for x in lines if x.startswith(b'>')]
    if len(headers)!=1: abort(f'{n}: expected one FASTA record')
    seq=b''.join(x.upper() for x in lines if not x.startswith(b'>')).decode('ascii')
    if not seq or any(b not in 'ACGTN' for b in seq): abort(f'{n}: invalid FASTA')
    return seq

def base_lib(name):
    return {'LDLR.2':'LDLR','SORT1.2':'SORT1'}.get(name,name)

def map_group(group,libraries,manual):
    if group in manual: return manual[group]
    if group in libraries: return group
    # Explicitly known GEO condition names, not arbitrary prefix matching.
    if re.fullmatch(r'PKLR_(24|48)h',group): return 'PKLR'
    if re.fullmatch(r'TERT-(HEK|GBM(?:-SiGABPA|-SiScramble)?)',group): return 'TERT'
    if group in ('ZRS-h13','ZRS-h13h2'): return 'ZRS'
    return None

def index(src,manual):
    libs={}; groups={}; bad=[]
    for n in sorted(src.files):
        m=LIB_RE.fullmatch(n)
        if m:
            gsm,lib,kind=m.groups()
            d=libs.setdefault(lib,{})
            if kind in d: abort('Duplicate '+lib+' '+kind)
            d[kind]=n; d['gsm']=gsm
    for n in sorted(src.files):
        m=COUNT_RE.fullmatch(n)
        if not m: continue
        gsm,grp,typ,r=m.groups(); lib=map_group(grp,libs,manual)
        if lib not in libs: bad.append((n,grp,lib or '',typ,r,'unmapped'));continue
        d=groups.setdefault((lib,grp),{})
        k=(typ.upper(),int(r))
        if k in d: abort('Duplicate count group/replicate: '+str((lib,grp,k)))
        d[k]=n
    return libs,groups,bad

def parse_assoc(src,name,lib,seq,flank):
    """Barcode -> integer construct id. Valid genotypes = exact 0/1/2 SNVs in target."""
    bc_to_id={}; ids={}; genos=[]; qc=C.Counter()
    permitted={lib,base_lib(lib)} # repeat-library labels in data use base name
    if lib=='GP1BB':permitted.add('GP1BA') # verified original FASTA header and association label
    n=len(seq)
    low,high=flank+1,n-flank
    with src.open(name) as f:
        for line in f:
            qc['lines']+=1
            fields=line.split()
            if not fields:qc['blank']+=1;continue
            barcode=fields[0]; g=None; reason=''
            if not barcode or any(x not in b'ACGT' for x in barcode):
                qc['invalid_barcode']+=1;continue
            if len(fields)>3: reason='more_than_two_changes'
            else:
                vals=[];positions=set()
                for token in fields[1:]:
                    m=SNV.fullmatch(token)
                    if not m: reason='non_snv_or_unparsed';break
                    lab,p,ref,alt=m.groups(); p=int(p);ref=ref.decode();alt=alt.decode()
                    if lab.decode() not in permitted:reason='wrong_label';break
                    if not 1<=p<=n or seq[p-1]!=ref or ref==alt:
                        reason='reference_mismatch';break
                    if not low<=p<=high: reason='flank_mutation';break
                    if p in positions:reason='multiple_at_same_position';break
                    positions.add(p);vals.append((p,alt))
                if not reason: g=tuple(sorted(vals))
            if g is None:
                qc[reason]+=1; gid=-1
            else:
                gid=ids.get(g)
                if gid is None:gid=len(genos);ids[g]=gid;genos.append(g)
                qc[f'valid_{len(g)}_snv_lines']+=1
            old=bc_to_id.get(barcode)
            if old is None: bc_to_id[barcode]=gid
            elif old!=gid:
                bc_to_id[barcode]=-1;qc['ambiguous_barcode_records']+=1
            else:qc['duplicate_records']+=1
    # Drop invalid/ambiguous entries; recompute genotype totals.
    bc_to_id={b:i for b,i in bc_to_id.items() if i>=0}
    totals=[0]*len(genos)
    for i in bc_to_id.values():totals[i]+=1
    qc['valid_unique_barcodes']=len(bc_to_id)
    qc['present_genotypes']=sum(x>0 for x in totals)
    return bc_to_id,ids,genos,totals,qc

def count_file(src,name,barcode_ids,mask,bit,min_umi):
    """The official file is barcode TAB UMI TAB raw-read count, grouped by barcode.
    A (barcode,UMI) with positive count contributes one, NOT raw-read depth.
    Barcode blocks must be lexically sorted; within blocks duplicates deduplicated.
    """
    qc=C.Counter(); prev=None; umis=set(); idx=None; mark=0
    with src.open(name) as f:
        for line in f:
            qc['lines']+=1
            fields=line.split()
            if len(fields)!=3:
                if qc['lines']==1 and fields and fields[0].lower() in (b'barcode',b'tag'):
                    qc['header']+=1;continue
                abort(f'{name}: malformed count row {qc["lines"]} (expected barcode UMI count)')
            bc,umi,reads=fields
            if bc!=prev:
                if prev is not None and bc<prev:abort(f'{name}: barcode order not sorted; cannot safely dedup')
                if idx is not None and len(umis)>=min_umi:
                    mask[idx]|=bit;mark+=1
                prev=bc;idx=barcode_ids.get(bc);umis.clear()
            if idx is not None:
                try: positive=int(reads)>0
                except ValueError:abort(f'{name}: invalid read count at {qc["lines"]}')
                if positive and umi and all(c in b'ACGT' for c in umi): umis.add(umi)
    if idx is not None and len(umis)>=min_umi:mask[idx]|=bit;mark+=1
    qc['eligible_barcodes']=mark;return qc

def count_support(src,group_files,bc_to_id,genos,min_umi,min_reps,log):
    reps=sorted({r for t,r in group_files if ('DNA',r) in group_files and ('RNA',r) in group_files})
    if not reps:return [],[],[]
    # Compact arrays: one bitmask per barcode, genotype index by immutable insertion order.
    gen_indices=array('I',bc_to_id.values()); barcode_ids={b:i for i,b in enumerate(bc_to_id)}
    mask=array('Q',[0])*len(gen_indices)
    if len(reps)>32:abort('More than 32 replicate pairs not supported')
    for i,r in enumerate(reps):
        for j,t in enumerate(('DNA','RNA')):
            n=group_files[t,r];note(f'  processing {n}')
            qc=count_file(src,n,barcode_ids,mask,1<<(2*i+j),min_umi);log(n,qc)
    per=[[0]*len(genos) for _ in reps]
    # Barcodes eligible in both DNA and RNA in the SAME replicate.
    for g,m in zip(gen_indices,mask):
        for i in range(len(reps)):
            if ((m>>(2*i))&3)==3:per[i][g]+=1
    return reps,per,gen_indices

def mutation(seq,p,k): return (p,BASES[BASES.index(seq[p-1])^k])
def slot_mask(support,a,j):
    if j[0]==a[0]:return 0
    return support(()) & support((a,)) & support((j,)) & support(tuple(sorted((a,j))))

def enough(mask, minimum):return bin(mask).count('1')>=minimum

def evaluate(seq,anchor,center,flank,support,minimum,universe):
    low,high=flank+1,len(seq)-flank
    masks=[]; slots=0; full_common=universe
    if not (low<=center<=high):return None
    for d in range(1,6):
        pairmask=0
        for k in (1,2,3):
            l,r=center-d,center+d
            if not low<=l<=high or not low<=r<=high:
                full_common=0;continue
            if seq[l-1] not in BASES or seq[r-1] not in BASES:
                full_common=0;continue
            left=slot_mask(support,anchor,mutation(seq,l,k))
            right=slot_mask(support,anchor,mutation(seq,r,k))
            slots+=int(enough(left,minimum))+int(enough(right,minimum))
            common=left & right
            full_common &= common
            if enough(common,minimum):pairmask|=1<<(k-1)
        masks.append(pairmask)
    return masks,slots,full_common

def screen(lib,group,mode,seq,ids,counts,threshold,flank,anchors,center_w,summary_w,ref_status,reps=(),per=(),all_cutoff=None):
    minimum=1 if mode=='association' else all_cutoff
    universe=1 if mode=='association' else (1<<len(per))-1
    avail=[int(x>=threshold) for x in counts] if mode=='association' else [
        sum((1<<i) for i,p in enumerate(per) if p[gid]>=threshold) for gid in range(len(counts))]
    def support(g):
        gid=ids.get(g)
        return 0 if gid is None else avail[gid]
    # If specified, screen exactly predeclared rows for that library; else scan all observed singleton anchors.
    choices=anchors if anchors is not None else [(g[0], 'candidate_scan') for g in ids if len(g)==1 and counts[ids[g]]>0]
    for a,label in sorted(choices):
        p,alt=a
        if not flank+1<=p<=len(seq)-flank or seq[p-1] not in BASES or alt not in BASES or alt==seq[p-1]:
            summary_w.writerow([lib,group,mode,ref_status,p,'?',alt,label,'invalid_anchor',0,0,0,0,0,0,0,0]);continue
        base_ok=enough(support(()) & support((a,)),minimum)
        data={}
        for shift in OFFSETS:
            v=evaluate(seq,a,p+shift,flank,support,minimum,universe)
            if v is None: continue
            masks,slots,common=v; nd=sum(x!=0 for x in masks);np=sum(bin(x).count('1') for x in masks)
            full=int(all(x==7 for x in masks) and enough(common,minimum))
            # Number of distinct 1215-protocol combinations: choose 4 of 5 distances, 3 unordered splits,
            # multiply eligible left/right-matched XOR-category counts across the 4 distances.
            combos=0
            for omitted in range(5):
                product=1
                for d,m in enumerate(masks):
                    if d!=omitted:product*=bin(m).count('1')
                combos+=3*product
            data[shift]=(full,nd,np,slots,combos,common)
            center_w.writerow([lib,group,mode,ref_status,p,seq[p-1],alt,label,shift,p+shift,*masks,nd,np,slots,combos,full,common])
        true=data.get(0,(0,0,0,0,0,0))
        full_pairs=sum(int(enough(true[5] & data.get(-x,(0,0,0,0,0,0))[5] & data.get(x,(0,0,0,0,0,0))[5],minimum)) for x in (15,30,45))
        partial_pairs=sum(data.get(-x,(0,0))[1]>=4 and data.get(x,(0,0))[1]>=4 for x in (15,30,45))
        # Strict cohort >=1 symmetric full pseudo pair; true full = 30 matched substitutions.
        status=('full_geometry' if base_ok and true[0] and full_pairs else
                'partial_geometry' if base_ok and true[1]>=4 and partial_pairs else
                'insufficient_coverage')
        summary_w.writerow([lib,group,mode,ref_status,p,seq[p-1],alt,label,status,int(base_ok),true[1],true[2],true[3],true[4],true[0],full_pairs,partial_pairs])

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input',required=True,help='Official uncompressed GSE126550_RAW.tar or extracted directory')
    ap.add_argument('--out',required=True,help='New output folder')
    ap.add_argument('--stage',choices=('association','counts'),default='association')
    ap.add_argument('--libraries',nargs='+',help='Optional exact library names e.g. RET MYCrs6983267')
    ap.add_argument('--anchors',help='Optional TSV: library,position,alt; externally defined 1-based FASTA coordinates only')
    ap.add_argument('--group-map',help='Optional TSV: group,library; verified count group map overrides')
    ap.add_argument('--borrow-reference',action='store_true',help='Allow LDLR.2/SORT1.2 provisional use of main library FASTA')
    ap.add_argument('--flank',type=int,default=20,help='Exclude flanks each end (GEO documents 20 bp); confirm for every library')
    ap.add_argument('--min-barcodes',type=int,default=2)
    ap.add_argument('--min-umi',type=int,default=1)
    ap.add_argument('--min-reps',type=int,default=2)
    args=ap.parse_args()
    if args.flank<0 or min(args.min_barcodes,args.min_umi,args.min_reps)<1:abort('Invalid thresholds')
    out=Path(args.out)
    if out.exists() and any(out.iterdir()):abort('Output folder must be new or empty; no overwrite')
    out.mkdir(parents=True,exist_ok=True)
    anchors= C.defaultdict(list) if args.anchors else None
    for r in load_tsv(args.anchors,('library','position','alt')):
        a=((int(r['position']),r['alt'].upper()),'predeclared_input')
        if a in anchors[r['library']]:abort('Duplicate anchor row')
        anchors[r['library']].append(a)
    manual={r['group']:r['library'] for r in load_tsv(args.group_map,('group','library'))}
    (out/'run_config.json').write_text(json.dumps(vars(args),indent=2,ensure_ascii=False),encoding='utf-8')
    src=Source(args.input)
    libs,groups,bad=index(src,manual)
    if not libs:abort('No .variants.txt.gz or .fa.gz library files located')
    if args.libraries and set(args.libraries)-set(libs):abort('Unknown libraries: '+str(set(args.libraries)-set(libs)))
    if anchors is not None and set(anchors)-set(libs):abort('Anchor TSV has unknown libraries')
    ff,fw=writer(out/'file_index.tsv',['file','group','library','type','replicate','status'])
    for lib,d in sorted(libs.items()):
        for kind in ('fa','variants.txt'):
            fw.writerow([d.get(kind,''),'',lib,kind,'','found' if kind in d else 'missing'])
    for (lib,group),d in sorted(groups.items()):
        for (typ,r),name in sorted(d.items()):fw.writerow([name,group,lib,typ,r,'mapped'])
    fw.writerows(bad);ff.close()
    if bad:note(f'WARNING: {len(bad)} count files unmapped, see file_index.tsv. Use --group-map after verifying.')
    cf,cw=writer(out/'center_coverage.tsv',['library','group','stage','reference_status','anchor_pos','ref','alt','anchor_label','offset','center','xor_mask_d1','xor_mask_d2','xor_mask_d3','xor_mask_d4','xor_mask_d5','paired_distances','paired_xor_classes','four_construct_slots','eligible_combinations','full_window','full_common_rep_mask'])
    sf,sw=writer(out/'anchor_summary.tsv',['library','group','stage','reference_status','anchor_pos','ref','alt','anchor_label','geometry_status','wt_anchor_available','true_paired_distances','true_paired_xor_classes','true_four_construct_slots','true_eligible_combinations','true_full_window','full_symmetric_pseudo_pairs','partial_symmetric_pseudo_pairs'])
    qf,qw=writer(out/'qc.tsv',['library','group','file','metric','value'])
    gf,gw=writer(out/'group_summary.tsv',['library','group','reference_status','paired_reps','status'])
    try:
        for lib,d in sorted(libs.items()):
            if args.libraries and lib not in args.libraries:continue
            if anchors is not None and lib not in anchors:continue
            note('Library '+lib)
            ref=d.get('fa'); status='own_fasta'
            if not ref and args.borrow_reference:
                ref=libs.get(base_lib(lib),{}).get('fa');status='borrowed_provisional'
            if not ref or not d.get('variants.txt'):
                gw.writerow([lib,'','missing','','missing_reference_or_map']);note('  skipped: missing reference or variant map');continue
            seq=refseq(src,ref)
            bc,ids,genos,totals,qc=parse_assoc(src,d['variants.txt'],lib,seq,args.flank)
            for k,v in sorted(qc.items()):qw.writerow([lib,'association',d['variants.txt'],k,v])
            note(f'  {len(bc):,} usable association barcodes; {sum(x>0 for x in totals):,} genotypes')
            selected=anchors[lib] if anchors is not None else None
            screen(lib,'association','association',seq,ids,totals,args.min_barcodes,args.flank,selected,cw,sw,status)
            gw.writerow([lib,'association',status,'','screened'])
            if args.stage=='counts':
                gl=[(g,x) for (l,g),x in groups.items() if l==lib]
                if not gl:gw.writerow([lib,'',status,'','no_count_group'])
                for g,files in sorted(gl):
                    def log(n,qc):
                        for k,v in sorted(qc.items()):qw.writerow([lib,g,n,k,v])
                    reps,per,_=count_support(src,files,bc,genos,args.min_umi,args.min_reps,log)
                    if len(reps)<args.min_reps:
                        gw.writerow([lib,g,status,','.join(map(str,reps)),'insufficient_paired_reps']);continue
                    screen(lib,g,'counts',seq,ids,totals,args.min_barcodes,args.flank,selected,cw,sw,status,reps,per,args.min_reps)
                    gw.writerow([lib,g,status,','.join(map(str,reps)),'screened'])
                    # Counts-stage per-genotype barcode support (not normalized expression).
                    fn=out/(f'{lib}__{g}__genotype_support.tsv.gz')
                    with gzip.open(fn,'wt',encoding='utf-8',newline='') as f:
                        w=csv.writer(f,delimiter='\t',lineterminator='\n')
                        w.writerow(['genotype','association_barcodes']+[f'paired_barcodes_rep{r}' for r in reps])
                        for i,gt in enumerate(genos):
                            if totals[i]:w.writerow([';'.join(f'{p}:{seq[p-1]}>{a}' for p,a in gt) or 'WT',totals[i],*[v[i] for v in per]])
            cf.flush();sf.flush();qf.flush();gf.flush()
            del bc,ids,genos,totals
    finally:
        for f in (cf,sf,qf,gf):f.close()
        src.close()
    (out/'COMPLETE.txt').write_text('Screening completed; no effect estimates or independent replication conclusions.\n',encoding='utf-8')
    note('DONE: '+str(out))
if __name__=='__main__':
    try:main()
    except (ValueError,OSError,tarfile.TarError) as e:
        print('FAILED:',e,file=sys.stderr);sys.exit(2)
