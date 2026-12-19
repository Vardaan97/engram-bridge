"""Fit direct linear probes of average Qwen block updates, with held-out R²."""
import torch
import numpy as np
from torch.nn import functional as F
from experiment import atomic_json


def ridge(x,targets,n_train,strength=.01):
    x=x.float()
    x-=x[:n_train].mean(0,keepdim=True)
    gram=x[:n_train].T@x[:n_train]
    gram.diagonal().add_(strength*gram.diagonal().mean().clamp_min(1.e-8))
    L=torch.linalg.cholesky(gram)
    scores={}
    for site,y in targets.items():
        y=y.to(device=x.device,dtype=torch.float32)
        y=y-y[:n_train].mean(0,keepdim=True)
        w=torch.cholesky_solve(x[:n_train].T@y[:n_train],L)
        residual=y[n_train:]-x[n_train:]@w
        scores[str(site)]=1-(residual.square().sum()/y[n_train:].square().sum().clamp_min(1.e-12)).item()
    return scores


@torch.no_grad()
def probe(part,stores,tr,ev,out,guard,batch=4,sites=(1,15,31),limits=(320,80)):
    targets={s:[] for s in sites}
    windows=[]
    ntrain=0
    for data,limit in zip((tr,ev),limits):
        for start in range(0,min(limit,len(data)),batch):
            guard()
            sl=slice(start,min(start+batch,limit,len(data)))
            ids=torch.tensor(data.ids[sl,:-1],dtype=torch.long)
            valid=data.valid[sl]
            mask=torch.tensor(valid,device=part.device)
            windows.append(data.win[sl][valid])
            if data is tr:
                ntrain+=int(valid.sum())
            with part.capture({i for s in sites for i in (s-1,s)}) as h:
                part.prefix(ids) if part.site>max(sites) else part.suffix(part.prefix(ids))
            for site in sites:
                delta=(h[site].float()-h[site-1].float()).unflatten(-1,(4,-1)).mean(-2)
                targets[site].append(delta[mask].cpu())
    windows=np.concatenate(windows)
    targets={s:torch.cat(seq) for s,seq in targets.items()}
    summary=dict(train=ntrain,held_out=len(windows)-ntrain,ridge_scale=.01,scores={})
    for layer,store in stores.items():
        w=store.wkv().to(part.device)
        v=w[4*(w.shape[0]//5):]
        for perm in (False,True):
            xs=[]
            for i in range(0,len(windows),1024):
                guard()
                f=store.read(windows[i:i+1024],perm,part.device)
                xs.append(F.linear(f.flatten(-2).to(v.dtype),v))
            key=f'L{layer}-'+('permuted' if perm else 'real')
            summary['scores'][key]=ridge(torch.cat(xs),targets,ntrain)
            print('probe',key,summary['scores'][key],flush=True)
            atomic_json(out/'probe.json',summary)
    return summary
