"""Stage 2, deterministic public records. Run only on a Linux CPU host."""
import argparse
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import re
import tarfile
import time
import numpy as np
import pyarrow.parquet as pq
from prepare import Sidecar, documents, digest, key, questions

os.environ['TOKENIZERS_PARALLELISM']='false'
WIKI_EN='https://huggingface.co/datasets/wikimedia/wikipedia/resolve/b04c8d1ceb2f5cd4588862100d08de323dccfbaa/20231101.en/train-00000-of-00041.parquet'
EN_SHA='382e7f6f09e488b24793a7f7cfc659879d5a22da2cf2efec6491665f0c019677'
NQ='https://huggingface.co/datasets/google-research-datasets/nq_open/resolve/5dd9790a83002ad084ddeb7c420dc716852c6f28/nq_open/validation-00000-of-00001.parquet'
NQ_SHA='b074bed0bccb56fa1551a8ac1c9c51ce89bc11c7fbb6a9c713b2c33a98531e12'
COUNTS=[('en',48828,1024),('hi',19531,768),('code',9766,768)]
WORD_BREAK=re.compile(r'(?<=\S) (?=\S)')


def qa_set(raw,nq,previous):
    old_questions=json.loads((previous/'qa.json').read_text())
    seen={key(r['question']) for r in old_questions}
    old_ids={r['id'] for r in old_questions}
    squad=[]
    for r in questions(raw,limit=1024):
        if r['id'] in old_ids or key(r['question']) in seen:
            continue
        seen.add(key(r['question']))
        squad.append(dict(r,source='squad'))
        if len(squad)==256:
            break
    openqa=[]
    rows=pq.read_table(nq).to_pylist()
    for i in np.random.default_rng(419).permutation(len(rows)):
        r=rows[i]
        question=r['question'].strip()
        answers=list(dict.fromkeys(a.strip() for a in r['answer'] if a.strip()))
        if not (16<=len(question)<=240 and answers and len(answers[0])<=70):
            continue
        if key(question) in seen:
            continue
        seen.add(key(question))
        openqa.append(dict(id=f'nq-open-dev-{i}',title='',question=question,
                           answers=answers,source='nq_open'))
        if len(openqa)==256:
            break
    assert len(openqa)==len(squad)==256,(len(openqa),len(squad))
    return [r for pair in zip(squad,openqa) for r in pair],old_questions


def docs(raw,domain):
    if domain=='en':
        pf=pq.ParquetFile(raw.parent/'v2raw/en-clean.parquet')
        for batch in pf.iter_batches(batch_size=128):
            for r in batch.to_pylist():
                yield r['title'],r['text']
        return
    if domain!='code':
        yield from documents(raw,domain)
        return
    with tarfile.open(raw/'python.tgz','r:gz') as tar:
        for m in tar:
            if not m.isfile() or not re.fullmatch(r'Python-3\.12\.8/Lib/(?:[A-Za-z_]\w*/)*[A-Za-z_]\w*\.py',m.name):
                continue
            if m.size>800000 or m.name.endswith(('antigravity.py','this.py')) or '/test/badsyntax' in m.name:
                continue
            try:
                text=tar.extractfile(m).read().decode('utf8')
            except UnicodeDecodeError:
                continue
            yield m.name,text


def jobs(args,qa,old):
    blocked={key(r['title']) for r in qa+old if r['title']}
    old_train={key(r['doc']) for r in json.loads((args.previous/'train.json').read_text())}
    old_eval={key(r['doc']) for r in json.loads((args.previous/'eval.json').read_text())}
    seen=set()
    content=set()
    def fingerprint(block):
        return hashlib.blake2b(np.asarray(block,dtype='<i4').tobytes(),digest_size=16).digest()
    earlier={fingerprint(x) for s in ('train','eval') for x in np.load(args.previous/f'{s}.ids.npy')}
    blocks=set()
    for domain,train,val in COUNTS:
        left={'train':train,'eval':val}
        for title,text in docs(args.raw,domain):
            k=key(title)
            if not k or k in blocked or k in seen or k in old_eval:
                continue
            seen.add(k)
            body=hashlib.sha256(text.encode()).digest()
            if body in content:
                continue
            content.add(body)
            h=hashlib.sha256((domain+'|'+k).encode()).digest()
            split='eval' if h[0]<36 else 'train'
            if not left[split] or (split=='eval' and k in old_train):
                continue
            ids=sc.ids(text)
            used=0
            for start in range(0,len(ids)-256,257):
                if not left[split] or used>=(48 if split=='train' else 8):
                    break
                block=ids[start:start+257]
                if max(block)>=248044 or sc.piece(block[0])[0]&0xc0==0x80:
                    continue
                sig=fingerprint(block)
                if sig in blocks or (split=='eval' and sig in earlier):
                    continue
                blocks.add(sig)
                yield split,domain,title,start,block
                used+=1
                left[split]-=1
            if not any(left.values()):
                break
        print(domain,'remaining',left,flush=True)
        if any(left.values()):
            raise ValueError(f'insufficient {domain} documents: {left}')


def suffix_windows(ids):
    # A single ASCII space bounded by non-whitespace starts a new pretoken in
    # 1214. No added token includes a space. Re-encode a suffix of the *current*
    # prefix from such a boundary. Fall back to the entire prefix if <4 ids.
    raw=b''.join(sc.piece(i) for i in ids)
    ends=np.cumsum([len(sc.piece(i)) for i in ids])
    text=raw.decode('utf8','ignore')
    breaks=[0]+[m.start() for m in WORD_BREAK.finditer(text)]
    win=np.full((len(ids),4),2,dtype=np.int32)
    valid=np.zeros(len(ids),dtype=bool)
    j=0
    for i,n in enumerate(ends):
        if n<len(raw) and raw[n]&0xc0==0x80:
            continue
        try:
            prefix=raw[:n].decode()
        except UnicodeDecodeError:
            continue
        while j+1<len(breaks) and breaks[j+1]<=len(prefix)-24:
            j+=1
        tail=sc.d.encode(prefix[breaks[j]:],add_special_tokens=False).ids[-4:]
        if j and len(tail)<4:
            tail=sc.d.encode(prefix,add_special_tokens=False).ids[-4:]
        if tail:
            win[i,:len(tail)]=sc.map[tail[::-1]]
            valid[i]=True
    return win,valid


def encode(item):
    i,(split,domain,title,start,ids)=item
    win,valid=suffix_windows(ids[:-1])
    if i%251==0 or i<10:
        w,m=sc.align(ids[:-1])
        if not np.array_equal(w,win) or not np.array_equal(m,valid):
            raise AssertionError((i,domain,title,start,np.where(np.any(w!=win,axis=1))))
    return split,dict(domain=domain,doc=title,offset=start),ids,win,valid


def main():
    global sc
    ap=argparse.ArgumentParser()
    base=Path(os.environ.get('ENGRAM_BRIDGE_ROOT', '/data')) / 'engram/data'
    ap.add_argument('--raw',type=Path,default=base/'raw')
    ap.add_argument('--previous',type=Path,default=base/'v1')
    ap.add_argument('--nq',type=Path,default=base/'v2raw/nq.parquet')
    ap.add_argument('--out',type=Path,default=base/'v3')
    ap.add_argument('--q',type=Path,default=Path(os.environ.get('ENGRAM_BRIDGE_ROOT', '/data')) / 'models/Qwen4-35B-A3B-BF16/tokenizer-compat/tokenizer.json')
    ap.add_argument('--d',type=Path,default=Path(os.environ.get('ENGRAM_BRIDGE_ROOT', '/data')) / 'engram/dsv41-1214/tokenizer.json')
    ap.add_argument('--workers',type=int,default=15)
    a=ap.parse_args()
    ref=json.loads((a.previous/'manifest.json').read_text())
    assert digest(a.q)==ref['q_sha'] and digest(a.d)==ref['d_sha']
    assert all(digest(a.raw/k)==v['sha256'] for k,v in ref['sources'].items())
    clean=a.raw.parent/'v2raw/en-clean.parquet'
    assert digest(clean)==EN_SHA
    assert digest(a.nq)==NQ_SHA
    assert all(digest(a.previous/k)==v for k,v in ref['files'].items())
    sc=Sidecar(a.q,a.d)
    added=json.loads(a.d.read_text())['added_tokens']
    assert not any(' ' in r['content'] or r.get('lstrip') or r.get('rstrip') for r in added)
    qa,old=qa_set(a.raw,a.nq,a.previous)
    print('QA ready',len(qa),flush=True)
    records={'train':[],'eval':[]}
    a.out.mkdir(parents=True,exist_ok=True)
    if (a.out/'manifest.json').exists():
        raise FileExistsError(a.out)
    t=time.monotonic()
    with mp.get_context('fork').Pool(a.workers) as pool:
        for i,(s,*row) in enumerate(pool.imap(encode,enumerate(jobs(a,qa,old)),chunksize=8)):
            records[s].append(row)
            if i%2000==0:
                print(i,row[0]['domain'],round(time.monotonic()-t,2),flush=True)
    files={}
    for split,rows in records.items():
        np.random.default_rng(419).shuffle(rows)
        meta,ids,win,valid=zip(*rows)
        for k,array in [('ids',np.asarray(ids,dtype=np.int32)),('win',np.stack(win)),('valid',np.stack(valid))]:
            p=a.out/f'{split}.{k}.npy'
            np.save(p,array)
            files[p.name]=digest(p)
        p=a.out/f'{split}.json'
        p.write_text(json.dumps(meta,ensure_ascii=False))
        files[p.name]=digest(p)
        print(split,len(rows)*256,'valid',float(np.mean(valid)),flush=True)
    p=a.out/'qa.json'
    p.write_text(json.dumps(qa,ensure_ascii=False))
    files[p.name]=digest(p)
    sources=ref['sources']
    del sources['en.parquet']
    sources['en-clean.parquet']=dict(url=WIKI_EN,license='CC BY-SA 3.0',attribution='English Wikipedia contributors, 2023-11-01',sha256=EN_SHA,bytes=clean.stat().st_size)
    sources['python.tgz']['attribution']='Python Software Foundation, CPython 3.12.8 Lib/**/*.py'
    sources['nq.parquet']=dict(url=NQ,license='CC BY-SA 3.0 (NQ-Open dataset card)',attribution='Natural Questions Open, Google Research, Lee et al., validation split',sha256=NQ_SHA,bytes=a.nq.stat().st_size)
    manifest=dict(version=3,length=256,counts=COUNTS,qa=len(qa),q_sha=digest(a.q),d_sha=digest(a.d),
                  files=files,sources=sources,previous=digest(a.previous/'manifest.json'))
    (a.out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print('DONE',round(time.monotonic()-t,2))


if __name__=='__main__':
    main()
