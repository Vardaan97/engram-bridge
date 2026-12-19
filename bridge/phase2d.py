"""Locked L1 -> block 3 confirmation. See PREREG-2D.md for the estimand."""
import argparse
import copy
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
import transformers

from address import Sidecar
from audit2d import corpus
from donors import Tables, DIGESTS
from early2c import EarlyPartition
from experiment import atomic_json, inputs, loaded, make_reader, sha, summarize, token_losses, train
from kernels2c import dispatch, verified, versions, NAMES
from phase2c import prepare_dense
from phase_cache import build, View
from phases import Budget, StopRequested
from run import check_qwen, Q_CONFIG, Q_INDEX
from stage2 import aggregate, qa_arm, qa_summary

HERE = Path(__file__).resolve().parent
SEEDS = (311, 457)
REAL, PERM, CONTROL, SWAP = 'stitched', 'stitched-permuted', 'qwen-only', 'address-swap'
PAIR = REAL+' minus '+PERM
ROWS = 114624193
PARAMETERS = 14155784
PREREG = 'eb6d69f86b4aae6ef147c11632fe8ea4dec6510b621856410a1a2d18f0332ba7'


def read(path):
    return json.loads(path.read_text())


def options(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--data', type=Path, default=Path(os.environ.get('ENGRAM_BRIDGE_ROOT', '/data')) / 'engram/data/phase2')
    p.add_argument('--qwen', type=Path, default=Path(os.environ.get('ENGRAM_BRIDGE_ROOT', '/data')) / 'models/Qwen4-35B-A3B-BF16')
    p.add_argument('--donor', type=Path, default=Path(os.environ.get('ENGRAM_BRIDGE_ROOT', '/data')) / 'engram/dsv41-1214')
    p.add_argument('--out', type=Path, default=Path(os.environ.get('ENGRAM_BRIDGE_ROOT', '/data')) / 'results/phaseD')
    p.add_argument('--cache-dir', type=Path, default=Path(os.environ.get('ENGRAM_BRIDGE_ROOT', '/data')) / 'engram/cache/phaseD')
    p.add_argument('--started', type=int)
    p.add_argument('--limit-usd', type=float, default=22.)
    p.add_argument('--execute', action='store_true')
    a = p.parse_args(argv)
    if not 0 < a.limit_usd <= 22 or (a.execute and not (a.started and 0 < a.started <= time.time()+5)):
        p.error('require original allocation epoch for execution and limit in (0,22]')
    a.seed, a.exact_tokens, a.rank, a.lr = SEEDS[0], 6000000, 128, .0005
    a.batch, a.accum, a.chunk, a.cache_batch, a.recompute = 16, 1, 128, 16, 4
    a.anchor, a.center, a.stage2, a.matched = .05, False, True, True
    a.qa_count, a.qa_batch, a.em_limit = 512, 16, 512
    return a


def settings(a, tr, info):
    if sha(HERE/'PREREG-2D.md') != PREREG:
        raise ValueError('preregistration changed')
    a.fingerprint = tr.fingerprint
    spec = dict(phase='D', prereg=PREREG, seeds=list(SEEDS), site=3, layer=1, ple='native',
                donor=DIGESTS[1], config=Q_CONFIG, index=Q_INDEX, data=tr.fingerprint,
                kernels=info, rows=ROWS, parameters=PARAMETERS, permutation_seed=193,
                code={p.name:sha(p) for p in HERE.glob('*.py')},
                **{k:getattr(a,k) for k in ('exact_tokens','rank','lr','batch','accum','chunk',
                    'anchor','center','matched','qa_count','qa_batch','em_limit','recompute','cache_batch')})
    path = a.out/'spec.json'
    if path.exists() and read(path) != spec:
        raise ValueError('changed Phase D run, code, data or kernel signature')
    atomic_json(path, spec)
    a.signature = spec


def prepare(a, part, tables, splits, report, refs):
    tr, screen, confirm = splits
    # Supply both held-out sets to the original two-input 2C gate. No scores,
    # updates or shuffle use this concatenation. Only plan() reads its windows.
    held = copy.copy(screen)
    held.ids = np.concatenate((screen.ids, confirm.ids))
    held.win = np.concatenate((screen.win, confirm.win))
    held.valid = np.concatenate((screen.valid, confirm.valid))
    held.meta = screen.meta + confirm.meta
    store, train_view, packed = prepare_dense(a, part, tables, tr, held, report, refs)
    if len(store.packed) != ROWS:
        raise ValueError('L1 union differs from offline audit')
    part.site = 3
    views = [train_view, copy.copy(screen), copy.copy(confirm)]
    views[1].win = packed.win[:len(screen)]
    views[2].win = packed.win[len(screen):]
    for arm in (REAL, CONTROL):
        reader = make_reader(part, store, arm, a.rank, matched=True)
        if sum(p.numel() for p in reader.parameters() if p.requires_grad) != PARAMETERS:
            raise ValueError('wrong parameter count for '+arm)
        del reader
    # screen and confirm both inherit split="eval". Separate roots are essential.
    return store, {label:(view, build(part, data, [3], a.cache_dir/label, a.signature,
                                     a.guard, batch=a.cache_batch)[3])
                   for label, data, view in zip(('train','screen','confirm'), splits, views, strict=True)}


@torch.no_grad()
def score(a, part, store, data, cache, arm, reader):
    """One suffix per reader. Reference replay must recompute its own prefix."""
    result = []
    for i in range(0,len(data),a.batch):
        a.guard()
        ii = np.arange(i,min(i+a.batch,len(data)))
        y = torch.tensor(data.ids[ii,1:], device=part.device, dtype=torch.long)
        if arm == 'bypass':
            h = cache.stock(ii).to(part.device)
        else:
            lookup = PERM if arm == SWAP else arm
            feats, valid = inputs(store, None, data.win[ii], data.valid[ii], part.device, lookup)
            x = (cache.get(ii) if cache is not None else
                 part.prefix(torch.tensor(data.ids[ii,:-1], dtype=torch.long)))
            h = part.suffix(x, reader, feats, valid)
        result.append(token_losses(part, h, y, a.chunk).cpu().numpy())
    values = np.concatenate(result)
    if not np.isfinite(values).all():
        raise ValueError('nonfinite '+arm+' losses')
    return values


def evaluate(a, part, store, dataset, arm, reader, folder):
    data, cache = dataset
    folder.mkdir(parents=True, exist_ok=True)
    path = folder/'losses.json'
    record = read(path) if path.exists() else dict(metadata=data.meta, losses={})
    if record['metadata'] != data.meta:
        raise ValueError('split changed')
    for name in ([REAL, SWAP] if arm == REAL else [arm]):
        values = score(a, part, store, data, cache, name, reader)
        tmp = folder/(name+'-nll.npy.tmp')
        with tmp.open('wb') as f:
            np.save(f,values)
        tmp.replace(folder/(name+'-nll.npy'))
        record['losses'][name] = values.mean(1,dtype=np.float64).tolist()
        print('Evaluated', folder, name, values.size, 'labels', flush=True)
    atomic_json(path,record)
    atomic_json(folder/'nll.json',summarize(data.meta, record['losses']))


def validate(folder, screen, arm, seed, datasets, qa):
    marker = read(folder/(arm+'.done.json'))
    if (marker['seed'], marker['arm']) != (seed,arm):
        raise ValueError('wrong arm receipt')
    for label, location in [('confirm',folder), ('screen',screen)]:
        rows = read(location/'losses.json')
        data = datasets[label][0]
        if rows['metadata'] != data.meta:
            raise ValueError('wrong metadata')
        for name in ([REAL, SWAP] if arm == REAL else [arm]):
            values = np.load(location/(name+'-nll.npy'), mmap_mode='r')
            if values.shape != data.valid.shape or not np.array_equal(
                    values.mean(1,dtype=np.float64), rows['losses'][name]):
                raise ValueError('inconsistent saved losses')
    records = read(folder/'qa-records.json')
    if [r['id'] for r in records] != [q['id'] for q in qa] or any(
            not {'gold_logp','em'} <= r['arms'][arm].keys() for r in records):
        raise ValueError('incomplete QA')
    if arm != 'bypass' and not (folder/(arm+'.pt')).is_file():
        raise ValueError('missing final checkpoint')


def fit(a, part, store, datasets, sc, qa):
    gold = {}
    folders, screens = [], []
    for seed in SEEDS:
        opts = copy.copy(a)
        opts.seed = seed
        folder = a.out/f'seed-{seed}'
        screen = a.out/'screen'/folder.name
        folders.append(folder)
        screens.append(screen)
        folder.mkdir(exist_ok=True)
        for arm in ['bypass',REAL,PERM]+([CONTROL] if seed == SEEDS[0] else []):
            a.guard()
            marker = folder/(arm+'.done.json')
            if not marker.exists():
                print('Starting', seed, arm, flush=True)
                reader = None if arm == 'bypass' else train(part,store,*datasets['train'],arm,folder,opts)
                evaluate(opts,part,store,datasets['confirm'],arm,reader,folder)
                evaluate(opts,part,store,datasets['screen'],arm,reader,screen)
                qa_arm(part,store,sc,qa,arm,reader,folder,a.qa_count,a.qa_batch,
                       gold_cache=gold,em_limit=a.em_limit,guard=a.guard)
                del reader
                atomic_json(marker,dict(seed=seed,arm=arm,finished=time.time()))
            validate(folder,screen,arm,seed,datasets,qa)
    a.guard()
    aggregate(a.out, folders)
    aggregate(a.out/'screen', screens)
    # Preserve the historical EM subset as a separate descriptive estimate.
    x,y = [read(p/'qa-records.json')[:128] for p in folders]
    for r,s in zip(x,y,strict=True):
        r['arms'] = {k:{'em':(r['arms'][k]['em']+s['arms'][k]['em'])/2}
                     for k in r['arms'] if k in s['arms']}
    atomic_json(a.out/'two-seed-em128.json',qa_summary(x))
    result = read(a.out/'two-seed-nll.json')['all']
    point = result['paired'][PAIR]
    atomic_json(a.out/'primary.json',dict(split='confirm', seeds=list(SEEDS), comparison=PAIR,
                labels=int(datasets['confirm'][0].valid.size), documents=result['documents'],
                success=point['ci95_delta_nll'][1] < 0, **point))


def subset(n,batch):
    full = n//batch
    if not full:
        raise ValueError('no complete batches')
    starts = np.linspace(0,full-1,min(16,full),dtype=int)*batch
    return (starts[:,None]+np.arange(batch)).ravel()


def replay(a, part, store, confirm, refs):
    ii = subset(len(confirm),a.batch)
    sample = View(confirm,ii)
    fast, reference = {}, {}
    with dispatch(refs) as calls:
        for seed in SEEDS:
            opts = copy.copy(a)
            opts.seed = seed
            folder = a.out/f'seed-{seed}'
            for arm in (REAL,PERM):
                a.guard()
                reader = loaded(part,store,arm,folder,opts)
                ref = score(opts,part,store,sample,None,arm,reader)
                del reader
                values = np.load(folder/(arm+'-nll.npy'),mmap_mode='r')[ii]
                for results, scores in ((fast,values),(reference,ref)):
                    results.setdefault(arm,[]).append(scores.mean(1,dtype=np.float64))
    expected = 4*(len(ii)//a.batch)*sum(hasattr(b,'linear_attn') for b in part.text.layers)
    if expected <= 0 or any(calls[k] != expected for k in NAMES):
        raise RuntimeError('reference replay dispatch mismatch')
    def delta(result):
        return float((np.mean(result[REAL],axis=0)-np.mean(result[PERM],axis=0)).mean())
    f,r = delta(fast),delta(reference)
    atomic_json(a.out/'reference.json',dict(indices=ii.tolist(),labels=int(sample.valid.size),
                calls=calls,fast_delta_nll=f,reference_delta_nll=r,reference_minus_fast=r-f,
                same_sign=bool(np.sign(f)==np.sign(r)),seeds=list(SEEDS)))


def run(a, part, tables, splits, sc, qa, report, refs):
    store, datasets = prepare(a,part,tables,splits,report,refs)
    fit(a,part,store,datasets,sc,qa)
    a.guard()
    replay(a,part,store,datasets['confirm'][0],refs)
    a.guard()
    atomic_json(a.out/'complete.json',dict(phase='D',finished=time.time()))


def main():
    a = options()
    if a.execute:
        a.out.mkdir(parents=True,exist_ok=True)
        a.guard = Budget(a.out,a.started,0,a.limit_usd)
        a.guard()
    if transformers.__version__ != '5.24.1':
        raise RuntimeError('use pinned Transformers')
    check_qwen(a.qwen)
    q,d = a.qwen/'tokenizer-compat/tokenizer.json',a.donor/'tokenizer.json'
    splits,qa = corpus(a.data)
    meta = read(a.data/'manifest.json')
    if sha(q)!=meta['q_sha'] or sha(d)!=meta['d_sha']:
        raise ValueError('wrong tokenizers')
    tables = Tables(a.donor,'1')
    if not a.execute:
        print('Phase D CPU preflight only')
        return
    if torch.cuda.device_count()!=1 or not torch.cuda.is_bf16_supported():
        raise RuntimeError('one dedicated BF16 GPU required')
    info = versions()
    tr = splits[0]
    settings(a,tr,info)
    if (a.out/'complete.json').exists():
        print('Phase D already complete')
        return
    sc = Sidecar(q,d)
    a.guard()
    part = EarlyPartition.load(a.qwen,'full',['cuda:0'],3,'grouped_mm')
    part.recompute = a.recompute
    if list(part.cfg.ple_layer_ids)!=[2] or part.text.layers[1].ple is None:
        raise ValueError('expected PLE only at zero-based block 1')
    first = {}
    for i,m in enumerate(tr.meta):
        first.setdefault(m['domain'],i)
    if set(first) != {'en','hi','code'}:
        raise ValueError('wrong training domains')
    windows = [torch.tensor(tr.ids[i:i+1,:-1],dtype=torch.long) for i in first.values()]
    with verified(part,windows,a.out,info,a.guard) as gate:
        run(a,part,tables,splits,sc,qa,*gate)


if __name__ == '__main__':
    try:
        main()
    except StopRequested as err:
        print('Stopped',str(err),flush=True)
        raise SystemExit(75)
