"""Held-out next-token and speculative-decoding diagnostics, no draft execution."""
import json
from collections import defaultdict

import numpy as np
import torch
from torch.nn import functional as F

from address import Layout
from experiment import activation,atomic_json,inputs,slices,summarize

TAPS=(19,23,27,31,35,39)


@torch.no_grad()
def head_metrics(head,stock,h,y,chunk):
    rows=[]
    for start in range(0,y.numel(),chunk):
        sl=slice(start,start+chunk)
        ref=F.log_softmax(head(stock.flatten(0,1)[sl]).float(),-1)
        lp=ref if stock is h else F.log_softmax(head(h.flatten(0,1)[sl]).float(),-1)
        p=lp.exp()
        target=y.flatten()[sl,None]
        rows.append(torch.stack([-lp.gather(1,target).squeeze(1),-ref.gather(1,target).squeeze(1),
                                 (ref.argmax(-1)==lp.argmax(-1)).float(),(p*(lp-ref)).sum(-1),
                                 1-.5*(p-ref.exp()).abs().sum(-1)],-1))
    return torch.cat(rows).reshape(*y.shape,5)


def paired_slice(metadata,losses,mask,arm,ref):
    docs=defaultdict(list)
    for j,m in enumerate(metadata):
        if mask[j].any():
            docs[(m['domain'],m['doc'])].append(j)
    if not docs:
        return None
    groups=list(docs.values())
    d=(losses[arm]-losses[ref])*mask
    numer=np.array([d[ii].sum(dtype=np.float64) for ii in groups])
    denom=np.array([mask[ii].sum() for ii in groups])
    idx=np.random.default_rng(187).integers(len(groups),size=(2000,len(groups)))
    delta=numer[idx].sum(1)/denom[idx].sum(1)
    return dict(n=int(denom.sum()),documents=len(groups),delta_nll=float(numer.sum()/denom.sum()),
                ci95=np.quantile(delta,[.025,.975]).tolist() if len(groups)>1 else None)


@torch.no_grad()
def evaluate_arm(part,store,data,cache,arm,reader,out,opts,*,swapped=False):
    out.mkdir(parents=True,exist_ok=True)
    run_name='address-swap' if swapped else arm
    lookup='stitched-permuted' if swapped else arm
    taps=[i for i in getattr(opts,'taps',TAPS) if i>=part.site]
    measurements=[]
    drift=defaultdict(list)
    gates=[]
    for i in range(0,len(data),opts.batch):
        opts.guard()
        ii=np.arange(i,min(i+opts.batch,len(data)))
        x=activation(part,data,ii,cache)
        y=torch.tensor(data.ids[ii,1:],device=part.device,dtype=torch.long)
        with part.capture(taps) as base:
            stock=part.suffix(x)
        if arm=='bypass':
            h=stock
            current=base
        else:
            f,m=inputs(store,Layout(),data.win[ii],data.valid[ii],part.device,lookup)
            with part.capture(taps) as current:
                h=part.suffix(x,reader,f,m)
            gates.append(reader.last_gate.cpu().numpy())
        for l in taps:
            a,b=base[l].float(),current[l].float()
            rel=(a-b).norm(dim=-1)/a.norm(dim=-1).clamp_min(1e-8)
            drift[l].append(torch.stack((rel,F.cosine_similarity(a,b,dim=-1)),-1).mean(1).cpu().numpy())
        measurements.append(head_metrics(part.model.lm_head,stock,h,y,opts.chunk).cpu().numpy())
    values=np.concatenate(measurements)
    if not np.isfinite(values).all():
        raise ValueError('nonfinite eval')
    baseline=values[:,:,1]
    f=out/'stock-nll.npy'
    if not f.exists():
        np.save(f,baseline)
    elif not np.allclose(np.load(f),baseline,atol=1e-4,rtol=1e-4):
        raise ValueError('bypass changed within experiment')
    np.save(out/(run_name+'-nll.npy'),values[:,:,0])
    p=out/'losses.json'
    prior=json.loads(p.read_text()) if p.exists() else dict(metadata=data.meta,losses={},diagnostics={})
    if prior['metadata']!=data.meta:
        raise ValueError('split changed')
    prior['losses']['bypass']=baseline.astype('float64').mean(1).tolist()
    prior['losses'][run_name]=values[:,:,0].astype('float64').mean(1).tolist()
    diagnostics=prior['diagnostics'][run_name]={}
    drift={l:np.concatenate(v) for l,v in drift.items()}
    gate=np.concatenate(gates) if gates else None
    for label,idx in slices(data.meta):
        agreement,kl,overlap=values[idx,:,2:].mean((0,1),dtype=np.float64)
        detail=dict(top1_agreement=agreement,stock_top1_retained=agreement,kl_bridged_to_stock=kl,
                    one_minus_tv=overlap,drift={})
        for l in getattr(opts,'taps',TAPS):
            rel,cos=drift[l][idx].mean(0,dtype=np.float64) if l in drift else (0.,1.)
            detail['drift'][str(l)]=dict(relative_l2=rel,cosine=cos,upstream=l<part.site)
        if gate is not None:
            g=gate[idx]
            detail['gate']=dict(mean=g.mean((0,1)).tolist(),p50=np.quantile(g,.50,axis=(0,1)).tolist(),
                                p95=np.quantile(g,.95,axis=(0,1)).tolist(),above_point2=(g>.2).mean((0,1)).tolist())
            active=g.max(-1)>.2
            detail['kl_by_gate']={k:float(values[idx,:,3][mask].mean()) if mask.any() else None
                                  for k,mask in [('active',active),('other',~active)]}
        diagnostics[label]=detail
    atomic_json(p,prior)
    summary=summarize(data.meta,prior['losses'])
    for name,by_slice in prior['diagnostics'].items():
        for label,detail in by_slice.items():
            summary[label]['arms'][name].update(detail)
    atomic_json(out/'nll.json',summary)
    per_token={'bypass':baseline}
    for name in prior['losses']:
        if name!='bypass':
            per_token[name]=np.load(out/(name+'-nll.npy'))
    # The primary hard stratum is set by bypass alone, shared across arms.
    hard=baseline>=np.quantile(baseline,.8)
    strata={'hard':hard,'aligned':data.valid,'unaligned':~data.valid}
    for label,idx in slices(data.meta):
        if label in ('in_source','out_of_source'):
            subset=np.zeros_like(hard)
            subset[idx]=True
            strata['hard_'+label]=hard&subset
    result={}
    for k,mask in strata.items():
        result[k]={a+' minus '+b:paired_slice(data.meta,per_token,mask,a,b)
                   for a,b in [('stitched','bypass'),('stitched','stitched-permuted'),
                               ('stitched','address-swap'),('stitched','qwen-only')] if a in per_token and b in per_token}
    atomic_json(out/'strata.json',result)
    print('Eval',str(out),run_name,'NLL',summary['all']['arms'][run_name]['nll'],
          'KL',diagnostics['all']['kl_bridged_to_stock'],'1-TV',diagnostics['all']['one_minus_tv'],flush=True)
    return summary
