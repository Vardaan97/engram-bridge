"""Entrypoint. With no --execute, only check paths, CPU manifests and disk budget."""
import argparse
import gc
import json
import os
from pathlib import Path
import shutil
import struct
import sys

import torch
import transformers

from address import Sidecar
from donors import Tables, DIGESTS, layers
from recipient import QWEN4
from stage2 import run_schedule
from experiment import Cache, Data, train, loaded, evaluate, qa_eval, atomic_json, sha
from qwen import Partition

Q_CONFIG='14f1a7430d1af641c545ad54bff3c0541994dc5a8061cd58245ff6f484a0b1ba'
Q_INDEX='0e83dee470bca51ebfd44394ac57cd7136e3ce497660af7c47c171348242e947'


def check_qwen(root):
    index=root/'model.safetensors.index.json'
    if sha(index)!=Q_INDEX or sha(root/'config.json')!=Q_CONFIG:
        raise ValueError('Require Qwen4-35B-A3B BF16 c93e56b8 config + index')
    mapping=json.loads(index.read_text())['weight_map']
    names=sorted({v for k,v in mapping.items() if k.startswith('model.language_model.') or k=='lm_head.weight'})
    for name in names:
        p=root/name
        if Path(str(p)+'.aria2').exists():
            raise RuntimeError(f'{p} still downloading')
        with p.open('rb') as f:
            n=struct.unpack('<Q',f.read(8))[0]
            if not 0<n<100000000:
                raise ValueError(f'invalid header {p}')
            header=json.loads(f.read(n))
        if n+8+max(v['data_offsets'][1] for k,v in header.items() if k!='__metadata__') != p.stat().st_size:
            raise ValueError(f'incomplete shard {p}')
        if any(k not in header for k,f in mapping.items() if f==name):
            raise ValueError(f'index disagrees with {p}')
    print('Qwen checkpoint index, config, lengths and headers OK',len(names),'shards')


def parser():
    ap=argparse.ArgumentParser()
    ap.add_argument('--qwen',type=Path,default=Path(os.environ.get('ENGRAM_BRIDGE_ROOT', '/data')) / 'models/Qwen4-35B-A3B-BF16')
    ap.add_argument('--donor',type=Path,default=Path(os.environ.get('ENGRAM_BRIDGE_ROOT', '/data')) / 'engram/dsv41-1214')
    ap.add_argument('--data',type=Path,default=Path(os.environ.get('ENGRAM_BRIDGE_ROOT', '/data')) / 'engram/data/v1')
    ap.add_argument('--out',type=Path,default=Path(os.environ.get('ENGRAM_BRIDGE_ROOT', '/data')) / 'engram/runs/bridge-v1')
    ap.add_argument('--devices',default='0',help='CUDA ordinals, e.g. 0 or 0,1 within the allocation')
    ap.add_argument('--mode',choices=['cache','pipeline'],default='cache')
    ap.add_argument('--stage',choices=['all','prefix','fit','eval','qa'],default='all')
    ap.add_argument('--arms',nargs='+',choices=['real','permuted','stitched','stitched-permuted','qwen-only'],
                    default=['real','permuted'])
    ap.add_argument('--site',type=int,default=31)
    ap.add_argument('--rank',type=int,default=256)
    ap.add_argument('--seed',type=int,default=71)
    ap.add_argument('--batch',type=int,default=2)
    ap.add_argument('--accum',type=int,default=8)
    ap.add_argument('--chunk',type=int,default=64)
    ap.add_argument('--lr',type=float,default=1e-4)
    ap.add_argument('--experts',choices=['grouped_mm','eager'],default='grouped_mm')
    limit=ap.add_mutually_exclusive_group()
    limit.add_argument('--train-records',type=int)
    limit.add_argument('--train-tokens',type=int)
    ap.add_argument('--donor-layer',choices=['1','14','both'],default='1')
    ap.add_argument('--cache-dir',type=Path)
    ap.add_argument('--stage2',action='store_true')
    ap.add_argument('--second-seed',type=int,default=193)
    ap.add_argument('--qa-batch',type=int,default=16)
    ap.add_argument('--eval-records',type=int)
    ap.add_argument('--qa-count',type=int,default=32)
    ap.add_argument('--qa-cpu-layers',type=int,default=0)
    ap.add_argument('--execute',action='store_true',help='Actually run on allocated GPUs')
    return ap


def main():
    a=parser().parse_args()
    if a.stage2 and (a.mode!='cache' or a.stage not in ('all','prefix') or a.seed==a.second_seed):
        raise ValueError('Stage 2 requires cache mode, all or prefix stage and distinct seeds')
    if a.donor_layer=='both' and any(k.startswith('stitched') for k in a.arms):
        raise ValueError('stitched arms require a single donor layer')
    if not 2<=a.site<40 or any(x is not None and x<=0 for x in (a.train_tokens,a.train_records,a.eval_records)):
        raise ValueError('invalid site or record limit')
    if min(a.batch,a.accum,a.chunk,a.rank,a.qa_batch)<=0 or a.qa_count<0 or not 0<=a.qa_cpu_layers<a.site:
        raise ValueError('invalid batch, rank, chunk or QA settings')
    devices=[f'cuda:{int(x)}' for x in a.devices.split(',')]
    if not 1<=len(devices)<=2 or len(set(devices))!=len(devices):
        raise ValueError('Use one or two distinct devices')
    if a.mode=='pipeline' and a.stage=='prefix':
        raise ValueError('pipeline has no cache stage')
    if transformers.__version__!='5.24.1':
        raise RuntimeError('Use the pinned 5.24.1 environment')
    check_qwen(a.qwen)
    store=Tables(a.donor,a.donor_layer)
    qfile=a.qwen/'tokenizer-compat/tokenizer.json'
    meta=json.loads((a.data/'manifest.json').read_text())
    if sha(qfile)!=meta['q_sha'] or sha(a.donor/'tokenizer.json')!=meta['d_sha']:
        raise ValueError('tokenizer mismatch')
    if a.train_tokens is not None:
        a.train_records,remainder=divmod(a.train_tokens,meta['length'])
        if remainder:
            raise ValueError('train-tokens must be a multiple of the record length')
    a.signature=dict(config=Q_CONFIG,index=Q_INDEX,donor=[DIGESTS[i] for i in layers(a.donor_layer)],site=a.site,experts=a.experts,
                     transformers=transformers.__version__,torch=str(torch.__version__),
                     precision='bf16',code={k:sha(Path(__file__).parent/k) for k in
                        ['memory.py','address.py','qwen.py','experiment.py','donors.py','recipient.py','stage2.py','run.py']})
    tr=Data(a.data,'train',a.train_records)
    ev=Data(a.data,'eval',a.eval_records)
    if ((a.train_records and len(tr)!=a.train_records) or (a.eval_records and len(ev)!=a.eval_records)
            or a.qa_count>meta['qa']):
        raise ValueError('requested more data than available')
    if a.stage2 and meta['version']!=2:
        raise ValueError('Stage 2 requires the audited data package')
    a.fingerprint=tr.fingerprint
    if meta['length']>2048 or meta['length']!=tr.ids.shape[1]-1:
        raise ValueError('context exceeds exact short path')
    if {m['doc'] for m in tr.meta} & {m['doc'] for m in ev.meta}:
        raise ValueError('overlapping train/eval documents')
    cached=a.mode=='cache'
    cache_sig={k:v for k,v in a.signature.items() if k not in ('donor','code')}
    cache_sig['backend']=a.signature['code']['qwen.py']
    cache_root=a.cache_dir or a.out/'cache'
    caches=[Cache(cache_root,d,cache_sig) for d in (tr,ev)] if cached else [None,None]
    need=sum(QWEN4.cache_bytes(len(d)*meta['length']) for d,c in zip((tr,ev),caches)
             if c and not c.manifest.exists())
    print('CPU preflight',len(tr)*meta['length'],'train tokens,',len(ev)*meta['length'],
          'eval tokens, additional cache GiB',round(need/2**30,2),flush=True)
    if not a.execute:
        print('Dry run only. No GPU accessed.')
        return
    a.out.mkdir(parents=True,exist_ok=True)
    if cached:
        cache_root.mkdir(exist_ok=True,parents=True)
    if need+2**30>shutil.disk_usage(cache_root if cached else a.out).free and a.stage in ('prefix','all'):
        raise ValueError('insufficient free disk for cache')
    for dev in devices:
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported() or torch.cuda.get_device_capability(dev)[0]<8:
            raise RuntimeError('BF16 GPU required')
    atomic_json(a.out/f'launch-{a.stage}.json',json.loads(json.dumps(vars(a),default=str)))
    def model(mode,cpu_layers=0):
        return Partition.load(a.qwen,mode,devices,a.site,a.experts,cpu_layers)
    if cached and a.stage in ('all','prefix') and need:
        part=model('prefix')
        for d,c in zip((tr,ev),caches):
            c.build(part,d,a.batch)
        del part
        gc.collect()
        torch.cuda.empty_cache()
    if a.stage=='prefix':
        for c in caches:
            c.open()
        return
    if a.stage2:
        for c in caches:
            c.open()
        qa_path=a.data/'qa.json'
        if sha(qa_path)!=meta['files']['qa.json']:
            raise ValueError('QA set changed')
        part=model('full' if a.qa_count else 'suffix',a.qa_cpu_layers)
        sc=Sidecar(qfile,a.donor/'tokenizer.json') if a.qa_count else None
        run_schedule(a,part,store,tr,ev,caches,sc,json.loads(qa_path.read_text()))
        return
    if a.stage!='qa':
        for c in caches:
            if c:
                c.open()
        part=model('suffix' if cached else 'full')
        if a.stage in ('fit','all'):
            for arm in a.arms:
                train(part,store,tr,caches[0],arm,a.out,a)
        if a.stage in ('eval','all'):
            readers={k:loaded(part,store,k,a.out,a) for k in ['bypass',*a.arms]}
            evaluate(part,store,ev,caches[1],readers,a.out,a)
            del readers
        del part
        gc.collect()
        torch.cuda.empty_cache()
    if a.stage in ('qa','all') and a.qa_count:
        qa_path=a.data/'qa.json'
        if sha(qa_path)!=meta['files']['qa.json']:
            raise ValueError('QA set changed')
        sc=Sidecar(qfile,a.donor/'tokenizer.json')
        part=model('full',a.qa_cpu_layers)
        readers={k:loaded(part,store,k,a.out,a) for k in ['bypass',*a.arms]}
        qa_eval(part,store,sc,json.loads(qa_path.read_text()),readers,a.out,a.qa_count)


if __name__=='__main__':
    main()
