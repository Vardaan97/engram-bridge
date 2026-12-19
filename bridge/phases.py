"""Separate selection (A) and locked confirmation (B). Never chains A into B."""
import argparse
import copy
import json
import math
import os
from pathlib import Path
import shutil
import time

import torch
import transformers

from address import Sidecar
from donors import Tables,DIGESTS
from experiment import atomic_json,Data,sha,train,loaded
from phase_cache import build,screen_split,View
from phase_eval import evaluate_arm
from probe import probe
from qwen import Partition
from run import check_qwen,Q_CONFIG,Q_INDEX
from stage2 import qa_arm,aggregate


class StopRequested(Exception):
    pass


class Budget:
    def __init__(self,out,start,spent,limit):
        self.out=out
        self.start=start
        self.spent=spent
        self.limit=limit
        self.logged=0

    def __call__(self):
        t=time.time()
        cost=(t-self.start)*5/3600
        reason=None
        if cost>=self.limit or self.spent+cost>=27.50:
            reason='time reserve reached'
        if (self.out/'STOP').exists() or (self.out.parent/'STOP').exists():
            reason='operator STOP'
        if t-self.logged>25 or reason:
            self.logged=t
            atomic_json(self.out/'budget.json',dict(start=self.start,now=t,rate_usd_hour=5,
                estimated_phase_usd=cost,estimated_stage2_usd=self.spent+cost,limit=self.limit,reason=reason))
        if reason:
            raise StopRequested(reason)


def options():
    p=argparse.ArgumentParser()
    p.add_argument('--phase',choices=['A','B'],required=True)
    p.add_argument('--data',type=Path,default=Path(os.environ.get('ENGRAM_BRIDGE_ROOT', '/data')) / 'engram/data/phase2')
    p.add_argument('--qwen',type=Path,default=Path(os.environ.get('ENGRAM_BRIDGE_ROOT', '/data')) / 'models/Qwen4-35B-A3B-BF16')
    p.add_argument('--donor',type=Path,default=Path(os.environ.get('ENGRAM_BRIDGE_ROOT', '/data')) / 'engram/dsv41-1214')
    p.add_argument('--cache-dir',type=Path,default=Path(os.environ.get('ENGRAM_BRIDGE_ROOT', '/data')) / 'engram/cache')
    p.add_argument('--out',type=Path)
    p.add_argument('--site',type=int,choices=[15,31])
    p.add_argument('--donor-layer',type=int,choices=[1,14])
    p.add_argument('--train-tokens',type=int)
    p.add_argument('--anchor',type=float,default=.05)
    p.add_argument('--center',action='store_true')
    p.add_argument('--rank',type=int,default=128)
    p.add_argument('--seed',type=int,default=71)
    p.add_argument('--second-seed',type=int,default=193)
    p.add_argument('--batch',type=int,default=2)
    p.add_argument('--accum',type=int,default=8)
    p.add_argument('--chunk',type=int,default=64)
    p.add_argument('--lr',type=float,default=.0005)
    p.add_argument('--eval-every',type=int,default=2500000)
    p.add_argument('--qa-count',type=int,default=512)
    p.add_argument('--qa-batch',type=int,default=16)
    p.add_argument('--em-limit',type=int,default=128)
    p.add_argument('--started',type=float,default=float(os.environ.get('STARTED',time.time())))
    p.add_argument('--spent',type=float)
    p.add_argument('--limit-usd',type=float)
    p.add_argument('--execute',action='store_true')
    a=p.parse_args()
    if a.phase=='B' and (not a.site or not a.donor_layer or a.spent is None or a.spent<=0):
        p.error('B needs an explicit winning site, donor layer and actual prior Stage 2 spend')
    if a.phase=='A' and (a.site or a.donor_layer):
        p.error('A tests a fixed grid')
    a.spent=0. if a.spent is None else a.spent
    if a.spent<0 or a.spent>=27.5 or a.started>time.time()+5:
        p.error('invalid prior spend or start time')
    a.limit_usd=a.limit_usd or (6.90 if a.phase=='A' else min(20.,27.5-a.spent))
    if a.limit_usd<=0 or a.spent+a.limit_usd>27.50001:
        p.error('reserve at least $0.50 for collection')
    a.out=a.out or Path(os.environ.get('ENGRAM_BRIDGE_ROOT', '/data')) / 'results'/('phase'+a.phase)
    a.cache_dir=a.cache_dir/('phase'+a.phase)
    a.exact_tokens=a.train_tokens or (2000000 if a.phase=='A' else (10000000 if a.site==15 else 20000000))
    if not 0<a.exact_tokens<=20000000 or min(a.chunk,a.rank,a.batch,a.accum,a.eval_every,a.qa_batch,a.lr)<=0:
        p.error('invalid size or rate')
    if not 0<=a.em_limit<=a.qa_count<=512 or a.anchor<0 or a.second_seed==a.seed:
        p.error('invalid QA settings, KL or seeds')
    a.matched=True
    a.stage2=True
    return a


def fit_pair(a,part,store,tr,ev,cache,folder,sc,qa,gold,*,control=False,swap=False):
    folder.mkdir(exist_ok=True,parents=True)
    result=None
    for arm in ['bypass','stitched','stitched-permuted']+(['qwen-only'] if control else []):
        a.guard()
        marker=folder/(arm+'.done.json')
        if marker.exists():
            result=json.loads((folder/'nll.json').read_text())
            continue
        print('Starting',folder,arm,flush=True)
        def intermediate(reader,name,count):
            # Fixed 64-record diagnostic from the reserved selection split.
            if hasattr(a,'monitor'):
                data,states=a.monitor
                evaluate_arm(part,store,data,states,name,reader,folder/f'at-{count}',a)
        a.intermediate=intermediate
        reader=None if arm=='bypass' else train(part,store,tr,cache[0],arm,folder,a)
        result=evaluate_arm(part,store,ev,cache[1],arm,reader,folder,a)
        if swap and arm=='stitched':
            result=evaluate_arm(part,store,ev,cache[1],arm,reader,folder,a,swapped=True)
        if a.qa_count:
            qa_arm(part,store,sc,qa,arm,reader,folder,a.qa_count,a.qa_batch,
                   gold_cache=gold,em_limit=a.em_limit,guard=a.guard)
        atomic_json(marker,dict(arm=arm,seed=a.seed,finished=time.time()))
        del reader
    return result


def run(a,part,stores,tr,screen,confirm,sc,qa):
    if a.phase=='A':
        if not (a.out/'probe.complete').exists():
            probe(part,stores,tr,screen,a.out,a.guard,**getattr(a,'probe_args',{}))
            (a.out/'probe.complete').touch()
        plan=getattr(a,'grid',[(1,31),(14,15),(1,15)])
        ev=screen
    else:
        plan=[(a.donor_layer,a.site)]
        ev=confirm
    sites=sorted(set(s for _,s in plan))
    part.site=max(sites)
    def caches(disabled,requested):
        root=a.cache_dir/('without-ple' if disabled else 'native')
        sig=dict(model=a.signature,disabled=disabled)
        return [build(part,d,requested,root,sig,a.guard,batch=getattr(a,'cache_batch',4)) for d in (tr,ev)]
    native=caches(False,sites)
    gold={}
    results=[]
    seed_dirs=[]
    for layer,site in plan:
        part.site=site
        setting=copy.copy(a)
        setting.signature=dict(a.signature,layer=layer,site=site,ple=True)
        pair=[c[site] for c in native]
        if a.phase=='B':
            monitor=View(screen,list(range(min(64,len(screen)))))
            monitor_cache=build(part,monitor,[site],a.cache_dir/'monitor',a.signature,a.guard)
            setting.monitor=(monitor,monitor_cache[site])
        for seed in ([a.seed] if a.phase=='A' else [a.seed,a.second_seed]):
            setting.seed=seed
            folder=a.out/(f'L{layer}-site{site}' if a.phase=='A' else f'seed-{seed}')
            summary=fit_pair(setting,part,stores[layer],tr,ev,pair,folder,sc,qa,gold,
                             control=a.phase=='B' and seed==a.seed,swap=a.phase=='B')
            delta=summary['out_of_source']['paired']['stitched minus stitched-permuted']['delta_nll']
            results.append(dict(layer=layer,site=site,seed=seed,external_delta=delta))
            atomic_json(a.out/'pairs.json',results)
            seed_dirs.append(folder)
    if a.phase=='B':
        aggregate(a.out,seed_dirs)
    else:
        winner=min(results,key=lambda r:r['external_delta'])
        atomic_json(a.out/'selection.json',winner)
        print('Screen selection for PLE ablation',winner,flush=True)
        part.site=winner['site']
        setting=copy.copy(a)
        setting.signature=dict(a.signature,layer=winner['layer'],site=part.site,ple=False)
        with part.no_ple():
            off=caches(True,[part.site])
            fit_pair(setting,part,stores[winner['layer']],tr,ev,[c[part.site] for c in off],
                     a.out/'without-ple',sc,qa,{})
    atomic_json(a.out/'complete.json',dict(phase=a.phase,finished=time.time()))


def main():
    a=options()
    if transformers.__version__!='5.24.1':
        raise RuntimeError('use pinned Transformers')
    check_qwen(a.qwen)
    q=a.qwen/'tokenizer-compat/tokenizer.json'
    d=a.donor/'tokenizer.json'
    meta=json.loads((a.data/'manifest.json').read_text())
    if meta!=json.loads((Path(__file__).parent/'checks/phase2-manifest.json').read_text()) or meta['version']!=3:
        raise ValueError('requires the clean corpus')
    if sha(q)!=meta['q_sha'] or sha(d)!=meta['d_sha'] or sha(a.data/'qa.json')!=meta['files']['qa.json']:
        raise ValueError('wrong tokenizer or QA')
    tr=Data(a.data,'train',math.ceil(a.exact_tokens/256))
    ev=Data(a.data,'eval')
    if len(tr)*256<a.exact_tokens or {r['doc'] for r in tr.meta}&{r['doc'] for r in ev.meta}:
        raise ValueError('short or overlapping data')
    screen,confirm=screen_split(ev)
    a.fingerprint=tr.fingerprint
    a.signature=dict(config=Q_CONFIG,index=Q_INDEX,data=a.fingerprint,phase=a.phase,anchor=a.anchor,
                     center=a.center,rank=a.rank,tokens=a.exact_tokens,seeds=[a.seed,a.second_seed],
                     lr=a.lr,batch=a.batch,accum=a.accum,qa=a.qa_count,em=a.em_limit,qa_batch=a.qa_batch,
                     torch=str(torch.__version__),transformers=transformers.__version__,
                     donors={str(k):DIGESTS[k] for k in ([1,14] if a.phase=='A' else [a.donor_layer])},
                     code={p.name:sha(p) for p in Path(__file__).parent.glob('*.py') if p.name in
                      {'address.py','memory.py','qwen.py','experiment.py','stage2.py','phase_cache.py',
                       'phase_eval.py','probe.py','phases.py','donors.py','recipient.py'}})
    print('Verified clean split',a.exact_tokens,'train',len(screen)*256,'screen',len(confirm)*256,'confirmation',flush=True)
    if not a.execute:
        print('CPU preflight only')
        return
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('an approved BF16 box is required')
    a.out.mkdir(parents=True,exist_ok=True)
    a.cache_dir.mkdir(parents=True,exist_ok=True)
    spec=a.out/'spec.json'
    settings=dict(signature=a.signature,site=a.site,layer=a.donor_layer)
    if spec.exists() and json.loads(spec.read_text())!=settings:
        raise ValueError('run directory belongs to a different experiment')
    atomic_json(spec,settings)
    a.guard=Budget(a.out,a.started,a.spent,a.limit_usd)
    try:
        a.guard()
        stores={i:Tables(a.donor,str(i)) for i in ([1,14] if a.phase=='A' else [a.donor_layer])}
        sc=Sidecar(q,d)
        qa=json.loads((a.data/'qa.json').read_text())
        part=Partition.load(a.qwen,'full',['cuda:0'],a.site or 31,'grouped_mm')
        run(a,part,stores,tr,screen,confirm,sc,qa)
        a.guard()
    except StopRequested as err:
        print('Stopped before completion',str(err),flush=True)
        raise SystemExit(75)


if __name__=='__main__':
    main()
