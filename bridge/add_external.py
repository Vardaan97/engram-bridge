"""Add disjoint, out-of-source evaluation. Preserve frozen base split files."""
import hashlib
import json
import os
from pathlib import Path
import re
import tarfile
import xml.etree.ElementTree as ET
import zipfile
import numpy as np
from prepare import digest,key,Sidecar

ROOT=Path(os.environ.get('ENGRAM_BRIDGE_ROOT', '/data')) / 'engram/data'
RAW=ROOT/'v2raw'
BASE=ROOT/'v3'
OUT=ROOT/'phase2'
DJANGO='https://files.pythonhosted.org/packages/e4/17/834e3e08d590dcc27d4cc3c5cd4e2fb757b7a92bab9de8ee402455732952/Django-5.1.5.tar.gz'
GV='https://object.pouta.csc.fi/OPUS-GlobalVoices/v2018q4/raw/'


def source(domain):
    if domain=='code':
        with tarfile.open(RAW/'django.tgz') as archive:
            for m in archive:
                if m.isfile() and re.fullmatch(r'Django-5\.1\.5/django/[\w/]+\.py',m.name) and m.size<=800000:
                    yield m.name,archive.extractfile(m).read().decode('utf8'),{}
    else:
        with zipfile.ZipFile(RAW/f'{domain}.zip') as archive:
            names=[s for s in archive.namelist() if s.endswith('.xml')]
            np.random.default_rng(327).shuffle(names)
            for name in names:
                raw=archive.read(name)
                if b'<!DOCTYPE' in raw:
                    raise ValueError('unexpected OPUS XML')
                root=ET.fromstring(raw)
                url=root.findtext('URL')
                if not url:
                    continue
                text='\n'.join(''.join(s.itertext()) for s in root.findall('.//s'))
                authors=[r.attrib.get('name','') for r in root if r.tag in ('AUTHOR','TRANSLATOR')]
                yield url,text,dict(authors=authors,member=name)


def main():
    OUT.mkdir(exist_ok=True)
    assert not (OUT/'manifest.json').exists()
    meta=json.loads((BASE/'manifest.json').read_text())
    sc=Sidecar(os.path.join(os.environ.get('ENGRAM_BRIDGE_ROOT', '/data'), 'models/Qwen4-35B-A3B-BF16/tokenizer-compat/tokenizer.json'),os.path.join(os.environ.get('ENGRAM_BRIDGE_ROOT', '/data'), 'engram/dsv41-1214/tokenizer.json'))
    records=json.loads((BASE/'eval.json').read_text())
    used={key(r['doc']) for folder in [BASE,ROOT/'v1'] for split in ['train','eval']
          for r in json.loads((folder/f'{split}.json').read_text())}
    blocks={hashlib.sha256(row).digest() for folder in [BASE,ROOT/'v1'] for split in ['train','eval']
            for row in np.load(folder/f'{split}.ids.npy',mmap_mode='r')}
    added=[]
    for domain in ('hi','en','code'):
        count=0
        for title,text,credit in source(domain):
            if not key(title) or key(title) in used:
                continue
            used.add(key(title))
            ids=sc.ids(text)
            for start in range(0,min(len(ids)-256,257*4),257):
                block=ids[start:start+257]
                if max(block)>=248044 or sc.piece(block[0])[0]&0xc0==0x80:
                    continue
                h=hashlib.sha256(np.asarray(block,dtype='<i4')).digest()
                if h in blocks:
                    continue
                blocks.add(h)
                w,m=sc.align(block[:-1])
                records.append(dict(doc=title,offset=start,domain='external_'+domain,**credit))
                added.append((np.array(block,np.int32),w,m))
                count+=1
                if count==384:
                    break
            if count==384:
                break
        docs=len({r['doc'] for r in records if r['domain']=='external_'+domain})
        print(domain,count*256,'labels',docs,'documents',flush=True)
        if count<100 or docs<40:
            raise ValueError('insufficient external source')
        meta['counts'].append(['external_'+domain,0,count])
    for k in meta['files']:
        if k.startswith('train.') or k=='qa.json':
            if not (OUT/k).exists():
                (OUT/k).hardlink_to(BASE/k)
    for name,rows in zip(['ids','win','valid'],zip(*added)):
        k=f'eval.{name}.npy'
        np.save(OUT/k,np.concatenate([np.load(BASE/k),np.stack(rows)]))
        meta['files'][k]=digest(OUT/k)
    (OUT/'eval.json').write_text(json.dumps(records,ensure_ascii=False))
    meta['files']['eval.json']=digest(OUT/'eval.json')
    meta['base_manifest']=digest(BASE/'manifest.json')
    for name,url,lic,credit in [('django.tgz',DJANGO,'BSD-3-Clause','Django Software Foundation, Django 5.1.5')]+[
        (f'{lang}.zip',GV+lang+'.zip','CC BY 3.0','Global Voices authors and translators in eval.json, OPUS 2018Q4, Tiedemann 2012') for lang in ('en','hi')]:
        p=RAW/name
        meta['sources'][name]=dict(url=url,license=lic,attribution=credit,bytes=p.stat().st_size,sha256=digest(p))
    assert meta['sources']['django.tgz']['sha256']=='19bbca786df50b9eca23cee79d495facf55c8f5c54c529d9bf1fe7b5ea086af3'
    (OUT/'manifest.json').write_text(json.dumps(meta,indent=2)+'\n')
    print('eval',len(records)*256,'total labels')


if __name__=='__main__':
    main()
