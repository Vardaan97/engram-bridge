"""Cache all requested pre-block inputs and the final stock mixed state in one pass."""
from pathlib import Path
from collections import Counter
import json
import numpy as np
import torch
from experiment import atomic_json


class View:
    def __init__(self,data,idx):
        self.ids,self.win,self.valid=(x[idx] for x in (data.ids,data.win,data.valid))
        self.meta=[data.meta[i] for i in idx]
        self.fingerprint=data.fingerprint
        self.split=data.split

    def __len__(self):
        return len(self.ids)


def screen_split(data,cap=64):
    # Entire documents stay together. Select in a stable order independently per domain.
    sizes=Counter((r['domain'],r['doc']) for r in data.meta)
    held=set()
    counts={}
    for r in data.meta:
        d=r['domain']
        k=(d,r['doc'])
        if counts.get(d,0)<cap and k not in held:
            held.add(k)
            counts[d]=counts.get(d,0)+sizes[k]
    m=np.array([(r['domain'],r['doc']) in held for r in data.meta])
    if m.all() or not m.any():
        raise ValueError('empty phase split')
    return View(data,np.where(m)[0]),View(data,np.where(~m)[0])


class States:
    def __init__(self,arrays,site):
        self.arrays=arrays
        self.site=site

    def get(self,ii):
        return torch.from_numpy(self.arrays[str(self.site)][ii]).view(torch.bfloat16)

    def stock(self,ii):
        return torch.from_numpy(self.arrays['stock'][ii]).view(torch.bfloat16)


@torch.no_grad()
def build(part,data,sites,root,sig,guard,batch=4):
    root=Path(root)/data.split
    root.mkdir(exist_ok=True,parents=True)
    stamp=root/'manifest.json'
    signature=dict(signature=sig,sites=list(sites),n=len(data),split=data.split,source=data.fingerprint)
    keys=[str(s) for s in sites]+['stock']
    if not stamp.exists():
        arrays={}
        for i in range(0,len(data),batch):
            guard()
            ids=torch.tensor(data.ids[i:i+batch,:-1],dtype=torch.long)
            with part.capture([s-1 for s in sites]) as states:
                stock=part.suffix(part.prefix(ids))
            results={str(s):states[s-1] for s in sites}
            results['stock']=stock
            for k,v in results.items():
                if not torch.isfinite(v).all():
                    raise ValueError(f'invalid prefix {k}')
                raw=v.contiguous().bfloat16().cpu().view(torch.uint16).numpy()
                if i==0:
                    arrays[k]=np.lib.format.open_memmap(root/(k+'.npy'),mode='w+',dtype=np.uint16,
                                                        shape=(len(data),*raw.shape[1:]))
                arrays[k][i:i+len(raw)]=raw
            if i%(batch*64)==0:
                print('Caching',root,sites,i,len(data),flush=True)
        for a in arrays.values():
            a.flush()
        atomic_json(stamp,signature)
    if json.loads(stamp.read_text())!=signature:
        raise ValueError('incompatible cache')
    arrays={k:np.load(root/(k+'.npy'),mmap_mode='r') for k in keys}
    return {s:States(arrays,s) for s in sites}
