"""One frozen prefix cache. Persist each arm's held-out results before the next fit."""
import json
import time
from collections import defaultdict
import numpy as np
import torch
from torch.nn import functional as F

from address import Layout
from experiment import atomic_json, evaluate, inputs, normalize, summarize, train

CORE=['real','permuted','qwen-only']
EXTRA=['stitched','stitched-permuted']


def schedule(seed,second,which):
    if seed==second:
        raise ValueError('two different seeds required')
    return [(seed,CORE+([] if which=='both' else EXTRA)),(second,CORE)]


def question_batches(sc,qa,batch,limit,max_new,budget):
    prepared=[]
    for i,r in enumerate(qa[:limit]):
        topic=f"Topic: {r['title'].replace('_',' ')}\n" if r['title'] else ''
        prompt=sc.ids(topic+f"Question: {r['question']}\nShort answer:")
        gold=sc.ids(' '+r['answers'][0])
        if not gold or len(prompt)+max(len(gold),max_new)>budget:
            raise ValueError('unscorable QA item '+r['id'])
        prepared.append((i,prompt,gold))
    prepared.sort(key=lambda row:len(row[1]))
    for i in range(0,len(prepared),batch):
        yield prepared[i:i+batch]


@torch.no_grad()
def qa_arm(part,store,sc,qa,arm,reader,out,limit,batch=16,max_new=14,*,gold_cache=None,em_limit=None,guard=lambda:None):
    """Right-padding is strictly in the future. Never score or decode a padded state."""
    qa=qa[:limit]
    if not qa or len(qa)!=limit:
        raise ValueError('QA count unavailable')
    layout=Layout()
    path=out/'qa-records.json'
    rows=[dict(id=r['id'],source=r.get('source','squad'),topic=r['title'],arms={}) for r in qa]
    if path.exists():
        prior=json.loads(path.read_text())
        if [r['id'] for r in prior]!=[r['id'] for r in rows]:
            raise ValueError('different QA set, use fresh output directory')
        rows=prior

    def forward(sequences,cache_key=None):
        n=max(map(len,sequences))
        x=np.zeros((len(sequences),n),dtype=np.int64)
        win=np.full((*x.shape,4),2,dtype=np.int32)
        valid=np.zeros(x.shape,dtype=bool)
        for j,seq in enumerate(sequences):
            x[j,:len(seq)]=seq
            if arm!='bypass':
                win[j,:len(seq)],valid[j,:len(seq)]=sc.align(seq)
        f,v=inputs(store,layout,win,valid,part.device,arm)
        if cache_key is not None and gold_cache is not None:
            if cache_key not in gold_cache:
                gold_cache[cache_key]=part.prefix(torch.from_numpy(x)).cpu()
            hidden=gold_cache[cache_key]
        else:
            hidden=part.prefix(torch.from_numpy(x))
        return part.suffix(hidden,reader,f,v)

    for chunk in question_batches(sc,qa,batch,limit,max_new,part.cfg.indexer_budget):
        guard()
        h=forward([p+g[:-1] for _,p,g in chunk],(part.site,tuple(i for i,_,_ in chunk)))
        queries=torch.cat([h[j,len(p)-1:len(p)-1+len(g)] for j,(_,p,g) in enumerate(chunk)])
        target=torch.tensor([x for _,_,g in chunk for x in g],device=h.device)
        ce=torch.cat([F.cross_entropy(part.model.lm_head(queries[i:i+64]).float(),target[i:i+64],reduction='none')
                      for i in range(0,len(queries),64)]).cpu()
        offset=0
        for i,_,g in chunk:
            logp=-ce[offset:offset+len(g)].sum().item()
            rows[i]['arms'][arm]=dict(gold_logp=logp,gold_logp_per_token=logp/len(g))
            offset+=len(g)
        chunk=[r for r in chunk if em_limit is None or r[0]<em_limit]
        if not chunk:
            continue
        generated={i:[] for i,_,_ in chunk}
        live=chunk
        for _ in range(max_new):
            guard()
            histories=[p+generated[i] for i,p,_ in live]
            h=forward(histories)
            final=torch.stack([h[j,len(seq)-1] for j,seq in enumerate(histories)])
            tokens=part.model.lm_head(final).argmax(-1).tolist()
            remaining=[]
            for row,tok in zip(live,tokens):
                i=row[0]
                if tok>=248044 or tok>=sc.q.get_vocab_size():
                    continue
                generated[i].append(tok)
                if '\n' not in sc.q.decode(generated[i]):
                    remaining.append(row)
            live=remaining
            if not live:
                break
        for i,tokens in generated.items():
            pred=sc.q.decode(tokens).split('\n')[0].strip()
            rows[i]['arms'][arm].update(prediction=pred,em=int(any(normalize(pred)==normalize(a) for a in qa[i]['answers'])))
    atomic_json(path,rows)
    summary=qa_summary(rows)
    atomic_json(out/'qa.json',summary)
    print('QA',arm,summary['all']['arms'][arm],flush=True)


def qa_summary(rows):
    result={}
    for source in ['all']+sorted({r['source'] for r in rows}):
        subset=[r for r in rows if source=='all' or r['source']==source]
        names=list(subset[0]['arms'])
        d=result[source]=dict(n=len(subset),arms={k:{} for k in names},paired={})
        for metric in ('em','gold_logp','gold_logp_per_token'):
            eligible=[r for r in subset if all(metric in r['arms'][k] for k in names)]
            d[metric+'_n']=len(eligible)
            if not eligible:
                continue
            clusters=defaultdict(list)
            for i,r in enumerate(eligible):
                clusters[(r['source'],r['topic'] or r['id'])].append(i)
            groups=list(clusters.values())
            indices=np.random.default_rng(187).integers(len(groups),size=(2000,len(groups)))
            size=np.array(list(map(len,groups)))[indices].sum(1)
            values={k:np.array([r['arms'][k][metric] for r in eligible]) for k in names}
            for k,x in values.items():
                d['arms'][k][metric]=float(x.mean())
                for ref in ('bypass','permuted','qwen-only','stitched-permuted'):
                    if k in (ref,'bypass') or ref not in names:
                        continue
                    delta=x-values[ref]
                    sums=np.array([delta[g].sum() for g in groups])
                    ci=np.quantile(sums[indices].sum(1)/size,[.025,.975]).tolist()
                    d['paired'].setdefault(k+' minus '+ref,{})[metric]=dict(delta=float(delta.mean()),
                        ci95=ci if len(groups)>1 else None)
    return result


def aggregate(root,seed_dirs):
    if not all((p/'losses.json').exists() for p in seed_dirs):
        return
    a,b=[json.loads((p/'losses.json').read_text()) for p in seed_dirs]
    if a['metadata']!=b['metadata']:
        raise ValueError('seed splits differ')
    shared=[k for k in a['losses'] if k in b['losses']]
    means={k:(np.array(a['losses'][k])+np.array(b['losses'][k]))/2 for k in shared}
    atomic_json(root/'two-seed-nll.json',summarize(a['metadata'],means))
    if all((p/'qa-records.json').exists() for p in seed_dirs):
        x,y=[json.loads((p/'qa-records.json').read_text()) for p in seed_dirs]
        if [r['id'] for r in x]!=[r['id'] for r in y]:
            raise ValueError('seed QA differs')
        for r,s in zip(x,y):
            r['arms']={k:{m:(r['arms'][k][m]+s['arms'][k][m])/2 for m in
                           ('em','gold_logp','gold_logp_per_token') if m in r['arms'][k] and m in s['arms'][k]}
                       for k in r['arms'] if k in s['arms']}
        atomic_json(root/'two-seed-qa.json',qa_summary(x))


def run_schedule(a,part,store,tr,ev,caches,sc,qa):
    """One resident backbone for cached training, batched QA and arm-by-arm evaluation."""
    plan=schedule(a.seed,a.second_seed,a.donor_layer)
    folders=[a.out/f'seed-{seed}' for seed,_ in plan]
    stock_cache={}
    began=time.monotonic()
    for (seed,arms),folder in zip(plan,folders):
        folder.mkdir(exist_ok=True,parents=True)
        opts=type(a)(**vars(a))
        opts.seed=seed
        opts.stage2=True
        signature=dict(model=a.signature,data=tr.fingerprint,train=len(tr),evaluation=len(ev),
                       seed=seed,rank=a.rank,lr=a.lr,batch=a.batch,accum=a.accum,qa=a.qa_count,
                       qa_batch=a.qa_batch,arms=arms)
        receipt=folder/'experiment.json'
        if receipt.exists() and json.loads(receipt.read_text())!=signature:
            raise ValueError('settings changed, use a new results directory')
        atomic_json(receipt,signature)
        for arm in ['bypass',*arms]:
            done=folder/(arm+'.done.json')
            if done.exists():
                if not (folder/'losses.json').exists() or (a.qa_count and not (folder/'qa-records.json').exists()):
                    raise ValueError('incomplete persisted results')
                continue
            if (a.out/'STOP').exists():
                print('Operator stopped at arm boundary',flush=True)
                return
            print('Starting',seed,arm,flush=True)
            reader=None if arm=='bypass' else train(part,store,tr,caches[0],arm,folder,opts)
            evaluate(part,store,ev,caches[1],{arm:reader},folder,opts,append=True,stock_cache=stock_cache)
            aggregate(a.out,folders)
            if a.qa_count:
                qa_arm(part,store,sc,qa,arm,reader,folder,a.qa_count,a.qa_batch)
                aggregate(a.out,folders)
            atomic_json(done,dict(seed=seed,arm=arm,elapsed=time.monotonic()-began))
            print('Finished',seed,arm,round(time.monotonic()-began,2),flush=True)
            del reader
    aggregate(a.out,folders)
    atomic_json(a.out/'complete.json',dict(elapsed=time.monotonic()-began,seeds=[s for s,_ in plan]))
