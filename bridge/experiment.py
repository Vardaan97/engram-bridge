"""Paired reader experiment. All resident weights except the reader stay frozen."""
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import re
import string
import time

import numpy as np
import torch
from torch.nn import functional as F

from address import Layout
from memory import Reader


def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def atomic_json(p, data):
    temp = p.with_suffix(p.suffix+'.tmp')
    temp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    temp.replace(p)


class Data:
    def __init__(self, path, split, limit=None):
        self.path=path
        self.split=split
        meta=json.loads((path/'manifest.json').read_text())
        for name, expected in meta['files'].items():
            if name.startswith(split+'.') and sha(path/name)!=expected:
                raise ValueError(f'data digest mismatch: {name}')
        self.ids,self.win,self.valid = [np.load(path/f'{split}.{k}.npy',mmap_mode='r')[:limit]
                                        for k in ('ids','win','valid')]
        self.meta=json.loads((path/f'{split}.json').read_text())[:limit]
        n,t=self.ids.shape
        if n==0 or self.win.shape!=(n,t-1,4) or self.valid.shape!=(n,t-1) or len(self.meta)!=n:
            raise ValueError('inconsistent records')
        self.fingerprint=sha(path/'manifest.json')

    def __len__(self):
        return len(self.ids)


class Cache:
    """Fixed-width records, manifest published only after a complete flush."""
    def __init__(self, root, data, signature):
        self.manifest=root/f'{data.split}.cache.json'
        self.file=root/f'{data.split}.hidden.npy'
        self.signature=dict(model=signature,data=data.fingerprint,records=len(data),layout='flat4-v1')

    @torch.no_grad()
    def build(self, part, data, batch):
        if self.manifest.exists():
            self.open()
            return
        self.file.parent.mkdir(parents=True,exist_ok=True)
        tmp=self.file.with_suffix('.tmp')
        out=None
        start=time.monotonic()
        for i in range(0,len(data),batch):
            ids=torch.tensor(data.ids[i:i+batch,:-1],dtype=torch.long)
            h=part.prefix(ids).contiguous().cpu()
            if h.dtype not in (torch.float32,torch.bfloat16) or not torch.isfinite(h).all():
                raise ValueError('invalid prefix states')
            raw=h.view(torch.uint16).numpy() if h.dtype==torch.bfloat16 else h.numpy()
            if out is None:
                out=np.lib.format.open_memmap(tmp,mode='w+',dtype=raw.dtype,shape=(len(data),*raw.shape[1:]))
            out[i:i+len(h)]=raw
            if i%(batch*32)==0:
                print('prefix',data.split,i+len(h),len(data),round(time.monotonic()-start,2),flush=True)
        out.flush()
        del out
        tmp.replace(self.file)
        atomic_json(self.manifest,self.signature)

    def open(self):
        if json.loads(self.manifest.read_text()) != self.signature:
            raise ValueError('stale prefix cache: use a new run directory')
        self.array=np.load(self.file,mmap_mode='r')
        if len(self.array)!=self.signature['records']:
            raise ValueError('incomplete cache')
        return self

    def get(self, ii):
        raw=torch.from_numpy(self.array[ii])
        return raw.view(torch.bfloat16) if raw.dtype==torch.uint16 else raw


def activation(part,data,ii,cache):
    if cache is not None:
        return cache.get(ii)
    return part.prefix(torch.tensor(data.ids[ii,:-1],dtype=torch.long))


def inputs(store,layout,windows,valid,device,arm):
    if arm=='bypass':
        return None,None
    if arm=='qwen-only':
        return None,torch.as_tensor(valid,device=device,dtype=torch.bool)
    if arm not in ('real','permuted','stitched','stitched-permuted'):
        raise ValueError(arm)
    if hasattr(store,'read'):
        return store.read(windows,arm.endswith('permuted'),device),torch.as_tensor(valid,device=device,dtype=torch.bool)
    rows=layout.rows(windows,permuted=arm.endswith('permuted'))
    return store.gather(rows,device),torch.as_tensor(valid,device=device,dtype=torch.bool)


def make_reader(part,store,arm,rank,*,center=False,matched=False):
    if arm=='bypass':
        return None
    wkv=store.wkv() if arm.startswith('stitched') else None
    qk=store.gate_product() if wkv is not None and hasattr(store,'gate_product') else None
    mean=store.projected_mean(wkv) if center and wkv is not None else None
    return Reader(part.cfg.hidden_size,rank,wkv,qwen_only=arm=='qwen-only',qk=qk,center=mean,
                  control_dim=5120 if matched and arm=='qwen-only' else None).to(part.device)


def token_losses(part,h,targets,chunk,denominator=None,stock=None,anchor=0.0,stats=None):
    """Keep only one chunk of vocabulary logits live, including during backward."""
    x=h.flatten(0,1)
    y=targets.flatten()
    grad=torch.empty_like(x) if denominator is not None else None
    losses=[]
    for start in range(0,len(x),chunk):
        sl=slice(start,start+chunk)
        u=x[sl].detach().requires_grad_(grad is not None)
        logits=part.model.lm_head(u).float()
        ce=F.cross_entropy(logits,y[sl],reduction='none')
        losses.append(ce.detach())
        if anchor:
            if stock is None:
                raise ValueError('KL anchor needs bypass hidden states')
            with torch.no_grad():
                ref=F.log_softmax(part.model.lm_head(stock.flatten(0,1)[sl]).float(),-1)
            lp=F.log_softmax(logits,-1)
            kl=(lp.exp()*(lp-ref)).sum(-1).masked_fill(y[sl]==-100,0)
            if stats is not None:
                stats.add_(kl.detach().sum())
            ce=ce+anchor*kl
            del ref,lp,kl
        if grad is not None:
            grad[sl]=torch.autograd.grad(ce.sum()/denominator,u)[0]
        del logits,ce,u
    if grad is not None:
        x.backward(grad)
    return torch.cat(losses).view_as(targets)


def checkpoint(path,reader,optimizer,step,signature):
    tmp=path.with_suffix('.tmp')
    torch.save(dict(reader=reader.state_dict(),optimizer=optimizer.state_dict(),step=step,
                    signature=signature),tmp)
    tmp.replace(path)


def train(part,store,data,cache,arm,out,settings):
    torch.manual_seed(settings.seed)
    reader=make_reader(part,store,arm,settings.rank,center=getattr(settings,'center',False),matched=getattr(settings,'matched',False))
    modern=getattr(settings,'matched',False)
    other=[p for p in reader.parameters() if p is not reader.bias and p is not reader.alpha]
    groups=[dict(params=other),dict(params=[reader.alpha],weight_decay=0.),dict(params=[reader.bias],weight_decay=0.)]
    opt=torch.optim.AdamW(groups if modern else reader.parameters(),lr=settings.lr,weight_decay=0.01)
    anchor=getattr(settings,'anchor',0.)
    guard=getattr(settings,'guard',None)
    if modern:
        print('reader parameters',sum(p.numel() for p in reader.parameters()),flush=True)
    layout=Layout()
    batch,accum=settings.batch,settings.accum
    stride=batch*accum
    nsteps=math.ceil(len(data)/stride)
    signature=dict(arm=arm,seed=settings.seed,rank=settings.rank,lr=settings.lr,
                   batch=batch,accum=accum,data=data.fingerprint,records=len(data),model=settings.signature)
    path=out/f'{arm}.pt'
    first=0
    if path.exists():
        saved=torch.load(path,map_location=part.device,weights_only=True)
        if saved['signature']!=signature:
            raise ValueError('incompatible checkpoint settings')
        reader.load_state_dict(saved['reader'])
        opt.load_state_dict(saved['optimizer'])
        first=saved['step']
    start=time.monotonic()
    # Both members of a pair see identical examples in identical order.
    order=np.arange(len(data))
    if getattr(settings,'stage2',False):
        np.random.default_rng(settings.seed).shuffle(order)
    for step in range(first,nsteps):
        indices=order[step*stride:(step+1)*stride]
        if guard is not None:
            guard()
        length=data.ids.shape[1]-1
        requested=getattr(settings,'exact_tokens',None) or len(data)*length
        denom=min(len(indices)*length,requested-step*stride*length)
        kl_sum=torch.zeros((),device=part.device)
        opt.zero_grad(set_to_none=True)
        warmup=max(1,math.ceil(.04*nsteps))
        rate=settings.lr*min(1.,(step+1)/warmup)
        if modern and step>=warmup:
            rate*=.5*(1+math.cos(math.pi*(step-warmup)/max(1,nsteps-warmup)))
        for g,group in enumerate(opt.param_groups):
            group['lr']=rate*(10 if modern and g==2 else 1)
        total=0.
        for j in range(0,len(indices),batch):
            ii=indices[j:j+batch]
            feats,valid=inputs(store,layout,data.win[ii],data.valid[ii],part.device,arm)
            prefix=activation(part,data,ii,cache)
            h=part.suffix(prefix,reader,feats,valid)
            y=torch.tensor(data.ids[ii,1:],device=part.device,dtype=torch.long)
            if denom<(j+len(ii))*length:
                y.flatten()[denom-j*length:]=-100
            stock=None
            if anchor:
                with torch.no_grad():
                    stock=cache.stock(ii).to(part.device) if hasattr(cache,'stock') else part.suffix(prefix)
            total+=token_losses(part,h,y,settings.chunk,denom,stock,anchor,kl_sum).sum().item()
        norm=torch.nn.utils.clip_grad_norm_(reader.parameters(),1.,error_if_nonfinite=True).item()
        if not math.isfinite(total) or (step==0 and norm==0):
            raise RuntimeError('nonfinite objective or dead reader')
        opt.step()
        if step%10==0 or step+1==nsteps:
            elapsed=time.monotonic()-start
            tokens=(min((step+1)*stride,len(data))-first*stride)*(data.ids.shape[1]-1)
            row=dict(arm=arm,step=step+1,steps=nsteps,nll=total/denom,grad=norm,
                     alpha=reader.alpha.detach().tolist(),bias=reader.bias.detach().tolist(),
                     mean_gate=reader.last_gate.mean((0,1)).tolist(),lr=rate,kl=kl_sum.item()/denom,
                     tokens_per_second=tokens/elapsed)
            if part.device.type=='cuda':
                row['peak_gib']=[torch.cuda.max_memory_allocated(i)/2**30 for i in range(torch.cuda.device_count())]
            print(json.dumps(row),flush=True)
            with (out/f'{arm}.jsonl').open('a') as f:
                f.write(json.dumps(row)+'\n')
        if getattr(settings,'intermediate',None) and step+1<nsteps:
            every=settings.eval_every
            if (step+1)*stride*length//every > step*stride*length//every:
                settings.intermediate(reader,arm,(step+1)*stride*length)
        if (step+1)%25==0 or step+1==nsteps:
            checkpoint(path,reader,opt,step+1,signature)
    return reader.eval()


def loaded(part,store,arm,out,settings):
    reader=make_reader(part,store,arm,settings.rank,center=getattr(settings,'center',False),matched=getattr(settings,'matched',False))
    if reader is not None:
        saved=torch.load(out/f'{arm}.pt',map_location='cpu',weights_only=True)
        sig=saved['signature']
        if (sig['seed']!=settings.seed or sig['model']!=settings.signature or sig['arm']!=arm or sig['rank']!=settings.rank or
                sig['data']!=settings.fingerprint or
                saved['step']!=math.ceil(sig['records']/(sig['batch']*sig['accum']))):
            raise ValueError('checkpoint config mismatch or training unfinished')
        reader.load_state_dict(saved['reader'])
        reader.eval()
    return reader


@torch.no_grad()
def compare_head(head,stock,h,y,chunk):
    """Exact vocabulary normalization in FP32. Keep KL direction explicit."""
    losses,agree,kl=[],[],[]
    x=h.flatten(0,1)
    base=stock.flatten(0,1)
    for i in range(0,len(x),chunk):
        sl=slice(i,i+chunk)
        lp=F.log_softmax(head(x[sl]).float(),-1)
        ref=lp if h is stock else F.log_softmax(head(base[sl]).float(),-1)
        losses.append(-lp.gather(1,y.flatten()[sl,None]).squeeze(1))
        agree.append((lp.argmax(-1)==ref.argmax(-1)).float())
        kl.append((lp.exp()*(lp-ref)).sum(-1))
    return [torch.cat(v).view_as(y).double().mean(-1).tolist() for v in (losses,agree,kl)]


def slices(metadata):
    yield 'all',list(range(len(metadata)))
    domains=sorted({m['domain'] for m in metadata})
    for d in domains:
        yield d,[i for i,m in enumerate(metadata) if m['domain']==d]
    for label,external in [('in_source',False),('out_of_source',True)]:
        idx=[i for i,m in enumerate(metadata) if m['domain'].startswith('external_')==external]
        if idx and len(idx)!=len(metadata):
            yield label,idx


@torch.no_grad()
def evaluate(part,store,data,cache,readers,out,settings,*,append=False,stock_cache=None):
    layout=Layout()
    path=out/'losses.json'
    saved=json.loads(path.read_text()) if append and path.exists() else {}
    if saved and saved['metadata']!=data.meta:
        raise ValueError('different evaluation split in existing results')
    losses=saved.get('losses',{})
    proxies=saved.get('proxies',{})
    for name in readers:
        losses[name]=[]
        proxies[name]={'agreement':[],'kl':[]}
    for i in range(0,len(data),settings.batch):
        ii=np.arange(i,min(i+settings.batch,len(data)))
        prefix=activation(part,data,ii,cache)
        y=torch.tensor(data.ids[ii,1:],device=part.device,dtype=torch.long)
        if stock_cache is not None and i in stock_cache:
            stock=stock_cache[i].to(part.device)
        else:
            stock=part.suffix(prefix)
            if stock_cache is not None:
                stock_cache[i]=stock.cpu()
        for arm,reader in readers.items():
            if arm=='bypass':
                h=stock
            else:
                features,valid=inputs(store,layout,data.win[ii],data.valid[ii],part.device,arm)
                h=part.suffix(prefix,reader,features,valid)
            ce,agree,kl=compare_head(part.model.lm_head,stock,h,y,settings.chunk)
            losses[arm].extend(ce)
            proxies[arm]['agreement'].extend(agree)
            proxies[arm]['kl'].extend(kl)
    atomic_json(path,dict(metadata=data.meta,losses=losses,proxies=proxies))
    summary=summarize(data.meta,losses)
    for label,idx in slices(data.meta):
        for name,v in proxies.items():
            agreement=float(np.mean(np.asarray(v['agreement'])[idx]))
            summary[label]['arms'][name].update(top1_agreement=agreement,
                stock_top1_retained=agreement,kl_bridged_to_stock=float(np.mean(np.asarray(v['kl'])[idx])))
    atomic_json(out/'nll.json',summary)
    print('eval',out,json.dumps(summary['all']),flush=True)
    return summary


def summarize(metadata,losses):
    """Resample documents together across arms. Tokens per record are identical."""
    rng=np.random.default_rng(187)
    out={}
    for domain,positions in slices(metadata):
        docs=defaultdict(list)
        for j in positions:
            m=metadata[j]
            docs[(m['domain'],m['doc'])].append(j)
        groups=list(docs.values())
        idx=np.concatenate(groups)
        sizes=np.array(list(map(len,groups)))
        samples=rng.integers(0,len(groups),size=(2000,len(groups)))
        d=out[domain]=dict(documents=len(groups),records=len(idx),arms={},paired={})
        for arm,values in losses.items():
            nll=float(np.mean(np.asarray(values)[idx]))
            d['arms'][arm]=dict(nll=nll,ppl=math.exp(nll))
        for arm,values in losses.items():
            for ref in ['bypass','permuted','stitched-permuted','qwen-only','address-swap']:
                if ref not in losses or ref==arm or arm=='bypass':
                    continue
                diff=np.asarray(values)-np.asarray(losses[ref])
                sums=np.array([diff[g].sum() for g in groups])
                delta=sums[samples].sum(1)/sizes[samples].sum(1)
                d['paired'][arm+' minus '+ref]=dict(
                    delta_nll=float(diff[idx].mean()),delta_ppl_percent=100*math.expm1(diff[idx].mean()),
                    ci95_delta_nll=np.quantile(delta,[.025,.975]).tolist() if len(groups)>1 else None)
    return out


def normalize(s):
    text=s.lower().translate(str.maketrans('','',string.punctuation))
    return ' '.join(re.sub(r'\b(a|an|the)\b',' ',text).split())


@torch.no_grad()
def qa_eval(part,store,sidecar,qa,readers,out,limit,max_new=14):
    """Closed-book probe. Use identical prefix IDs for scoring and greedy decoding."""
    layout=Layout()
    records=[]
    for r in qa[:limit]:
        prompt=f"Topic: {r['title'].replace('_',' ')}\nQuestion: {r['question']}\nShort answer:"
        ids=sidecar.ids(prompt)
        gold=sidecar.ids(' '+r['answers'][0])
        if not gold or len(ids)+max(len(gold),max_new)>part.cfg.indexer_budget:
            continue
        x=ids+gold[:-1]
        prefix=part.prefix(torch.tensor([x]))
        w,m=sidecar.align(x)
        record={'id':r['id'],'arms':{}}
        for arm,reader in readers.items():
            feats,mask=inputs(store,layout,w[None],m[None],part.device,arm)
            h=part.suffix(prefix,reader,feats,mask)
            logits=part.model.lm_head(h[:,len(ids)-1:]).float()[0]
            nll=F.cross_entropy(logits,torch.tensor(gold,device=part.device),reduction='sum')
            # Recompute on prompt alone so generated output never sees gold tokens.
            generated=[]
            for _ in range(max_new):
                history=ids+generated
                w1,m1=sidecar.align(history)
                f,v=inputs(store,layout,w1[None],m1[None],part.device,arm)
                hidden=part.suffix(part.prefix(torch.tensor([history])),reader,f,v)
                token=int(part.model.lm_head(hidden[:,-1:]).argmax(-1).item())
                if token>=248044 or token>=sidecar.q.get_vocab_size():
                    break
                generated.append(token)
                if '\n' in sidecar.q.decode(generated):
                    break
            answer=sidecar.q.decode(generated).split('\n')[0].strip()
            match=any(normalize(answer)==normalize(a) for a in r['answers'])
            record['arms'][arm]=dict(prediction=answer,em=int(match),gold_logp=-nll.item(),
                                     gold_logp_per_token=-nll.item()/len(gold))
        records.append(record)
        if len(records)%10==0:
            atomic_json(out/'qa-records.json',records)
            print('QA',len(records),flush=True)
    if not records:
        raise ValueError('empty QA evaluation')
    atomic_json(out/'qa-records.json',records)
    summary={arm:{metric:float(np.mean([r['arms'][arm][metric] for r in records]))
                  for metric in ['em','gold_logp','gold_logp_per_token']} for arm in readers}
    atomic_json(out/'qa.json',dict(count=len(records),arms=summary))
    print('QA',len(records),summary,flush=True)
    return summary
