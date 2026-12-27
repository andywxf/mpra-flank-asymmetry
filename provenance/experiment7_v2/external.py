import requests,io,zipfile,gzip,struct,zlib,hashlib
from pathlib import Path
OUT=Path(__file__).resolve().parent if '__file__' in globals() else Path('experiment7_v2')
url='https://zenodo.org/records/15297965/files/data_MPRA.zip?download=1'
s=requests.Session()
s.mount('https://',requests.adapters.HTTPAdapter(max_retries=4))
def get(rg):
    r=s.get(url,headers={'Range':'bytes='+rg},timeout=90)
    r.raise_for_status()
    assert r.status_code==206 and r.headers['Content-Range'].endswith('/929286104')
    return r.content
def members():
    tail=get('-65536')
    return [i for i in zipfile.ZipFile(io.BytesIO(tail)).infolist() if '/Activity/' in i.filename and ('HepG2' in i.filename or 'K562' in i.filename)]
def fetch(i):
    start=929286104-65536+i.header_offset
    data=get(f'{start}-{start+i.compress_size+500}')
    assert data[:4]==b'PK\x03\x04'
    n,m=struct.unpack_from('<HH',data,26)
    assert data[30:30+n].decode()==i.filename
    payload=data[30+n+m:30+n+m+i.compress_size]
    b=zlib.decompress(payload,-15) if i.compress_type==8 else payload
    assert len(b)==i.file_size and zlib.crc32(b)==i.CRC
    return b

import time,pandas as pd
from prepare import save,OLD

def main():
    tab=OUT/'tables.zip'
    if not tab.exists():
        b=s.get(url.replace('data_MPRA','tables'),timeout=90).content
        assert hashlib.md5(b).hexdigest()=='0333cd1e5573eef58f1e283fb973ac63'
        tab.write_bytes(b)
    assert hashlib.md5(tab.read_bytes()).hexdigest()=='0333cd1e5573eef58f1e283fb973ac63'
    seq=pd.read_csv(OLD/'paired_background_dataset.tsv',sep='\t',usecols=['element_id','sequence_R','sequence_A']).drop_duplicates()
    with zipfile.ZipFile(tab) as z:
        t=pd.read_csv(z.open('tables/stable2.txt.gz'),compression='gzip',sep='\t')
    seq['variant']='chr'+seq.element_id.str[:-3]
    chk=seq.merge(t)
    assert len(chk)==114 and chk.sequence_R.eq(chk.allele1_oligo).all() and chk.sequence_A.eq(chk.allele2_oligo).all()
    save(chk[['variant','element_id','duplicate']],'external_sequence_match.tsv')
    ids={e[:-3]+':'+a+':wC':e for e in seq.element_id for a in 'RA'}
    cache=OUT/'public_cache'
    cache.mkdir(exist_ok=True)
    records=[];manifest=[]
    for i in members():
        f=cache/Path(i.filename).name
        if not f.exists():
            for retry in range(4):
                try:
                    b=fetch(i)
                    f.write_bytes(b)
                    break
                except Exception as e:
                    print(i.filename,repr(e)[:200],flush=True)
                    time.sleep(3+2*retry)
        if not f.exists():
            print('missing',f.name);continue
        b=f.read_bytes()
        assert zlib.crc32(b)==i.CRC
        parts=[]
        for df in pd.read_csv(f,sep='\t',chunksize=30000,dtype=str):
            parts.append(df[df.ID.isin(ids)])
        sub=pd.concat(parts).copy()
        sub['cell_type']='HEPG2' if 'HepG2' in f.name else 'K562'
        sub['source']=f.name
        sub['element_id']=sub.ID.map(ids)
        manifest.append([url,i.filename,i.file_size,i.CRC,hashlib.sha256(b).hexdigest(),len(sub)])
        records.append(sub)
        print(f.name,len(sub),flush=True)
        save(pd.concat(records),'external_matched.tsv')
        save(pd.DataFrame(manifest,columns=['url','member','bytes','crc32','sha256','matched']),'external_sources.tsv')
    assert len(records)==len(members())
if __name__=='__main__':main()
