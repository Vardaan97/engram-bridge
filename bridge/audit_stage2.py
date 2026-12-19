"""Independent stage-2 split audit and optional slow prefix oracle on the CPU host."""
import argparse
from collections import Counter
import hashlib
import json
import multiprocessing as mp
import numpy as np
import os
from pathlib import Path
from prepare import digest,key,Sidecar


def check_record(pair):
    split,i=pair
    ids,win,valid=tables[split]
    w,m=sc.align(ids[i,:-1])
    if not np.array_equal(w,win[i]) or not np.array_equal(m,valid[i]):
        raise ValueError((split,i,'oracle mismatch'))
    return 1


def main():
    global sc,tables
    p=argparse.ArgumentParser()
    p.add_argument('--data',type=Path,default=Path(os.environ.get('ENGRAM_BRIDGE_ROOT', '/data')) / 'engram/data/phase2')
    p.add_argument('--prior',type=Path,default=Path(os.environ.get('ENGRAM_BRIDGE_ROOT', '/data')) / 'engram/data/v1')
    p.add_argument('--workers',type=int,default=0)
    a=p.parse_args()
    root=a.data
    meta=json.loads((root/'manifest.json').read_text())
    assert all(digest(root/k)==v for k,v in meta['files'].items())
    assert digest(a.prior/'manifest.json')==meta['previous']
    qa=json.loads((root/'qa.json').read_text())
    earlier=json.loads((a.prior/'qa.json').read_text())
    assert len(qa)==len({key(r['question']) for r in qa})>=500
    assert not {key(r['question']) for r in qa}&{key(r['question']) for r in earlier}
    print('QA',Counter(r['source'] for r in qa))
    def docs(path,s):
        return {key(r['doc']) for r in json.loads((path/f'{s}.json').read_text())}
    train=docs(root,'train')
    val=docs(root,'eval')
    assert not train & (val|docs(a.prior,'eval'))
    assert not val & (docs(a.prior,'train')|docs(a.prior,'eval'))
    assert not train & {key(r['title']) for r in qa+earlier if r['title']}
    tables={}
    seen=set()
    for s in ['train','eval']:
        tables[s]=[np.load(root/f'{s}.{k}.npy',mmap_mode='r') for k in ('ids','win','valid')]
        ids,w,m=tables[s]
        assert len(ids)==(78125 if s=='train' else sum(x[2] for x in meta['counts']))
        assert ids.shape[1]==257 and w.shape==(len(ids),256,4) and m.shape==(len(ids),256)
        assert np.all(w>=0) and np.all(w<99092)
        for row in ids:
            h=hashlib.sha256(row).digest()
            if h in seen:
                raise ValueError('repeated block')
            seen.add(h)
        rows=json.loads((root/f'{s}.json').read_text())
        for d in sorted({r['domain'] for r in rows}):
            selected=[r for r in rows if r['domain']==d]
            print(s,d,len(selected)*256,'labels',len({r['doc'] for r in selected}),'documents')
    print('PASS disjoint documents, unique blocks, hashes, counts and QA splits',flush=True)
    if a.workers:
        sc=Sidecar(os.path.join(os.environ.get('ENGRAM_BRIDGE_ROOT', '/data'), 'models/Qwen4-35B-A3B-BF16/tokenizer-compat/tokenizer.json'),
                   os.path.join(os.environ.get('ENGRAM_BRIDGE_ROOT', '/data'), 'engram/dsv41-1214/tokenizer.json'))
        jobs=((s,i) for s in ('eval','train') for i in range(len(tables[s][0])))
        with mp.get_context('fork').Pool(a.workers) as pool:
            for n,_ in enumerate(pool.imap(check_record,jobs,chunksize=8),1):
                if n%4000==0:
                    print('oracle',n,flush=True)
        print('PASS all',n*256,'positions against exact full prefix oracle')


if __name__=='__main__':
    main()
