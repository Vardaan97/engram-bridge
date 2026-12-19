"""Locked matched-capacity follow-up. See PREREG-2E.md."""
import argparse
import copy
from contextlib import nullcontext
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
from experiment import atomic_json, loaded, sha, summarize, train
from kernels2c import dispatch, verified, versions, NAMES
import phase2d as d
from phase2d import read, SEEDS, CONTROL
from phase_cache import View
from phases import Budget, StopRequested
import prior2e as prior
from reader2e import combined_factory, make_combined
from run import check_qwen, Q_CONFIG, Q_INDEX
from stage2 import qa_arm, qa_summary

HERE = Path(__file__).resolve().parent
PREREG = '9291ee7f00d6301c5e6d13384191dcaab6c117aff6a7c1ee9da97ada7be69fe8'
REAL, PERM = 'combined-real', 'combined-permuted'
# Keep 2D's native input routing, trainer, QA and bootstrap reference names.
# Each fit gets its own public arm directory and Phase E checkpoint signature.
ROUTE = {REAL: d.REAL, PERM: d.PERM, CONTROL: CONTROL}
ORDER = ((311, REAL), (311, CONTROL), (311, PERM), (457, CONTROL))
PRIMARY = REAL+' minus '+CONTROL


def options(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--data', type=Path, default=Path(os.environ.get('ENGRAM_BRIDGE_ROOT', '/data')) / 'engram/data/phase2')
    p.add_argument('--qwen', type=Path, default=Path(os.environ.get('ENGRAM_BRIDGE_ROOT', '/data')) / 'models/Qwen4-35B-A3B-BF16')
    p.add_argument('--donor', type=Path, default=Path(os.environ.get('ENGRAM_BRIDGE_ROOT', '/data')) / 'engram/dsv41-1214')
    p.add_argument('--prior', type=Path, default=Path(os.environ.get('ENGRAM_BRIDGE_ROOT', '/data')) / 'phase2d')
    p.add_argument('--out', type=Path, default=Path(os.environ.get('ENGRAM_BRIDGE_ROOT', '/data')) / 'results/phaseE')
    p.add_argument('--cache-dir', type=Path, default=Path(os.environ.get('ENGRAM_BRIDGE_ROOT', '/data')) / 'engram/cache/phaseE')
    p.add_argument('--started', type=int)
    p.add_argument('--limit-usd', type=float, default=12.)
    p.add_argument('--execute', action='store_true')
    a = p.parse_args(argv)
    if not 0 < a.limit_usd <= 12 or (a.execute and not (a.started and 0 < a.started <= time.time()+5)):
        p.error('require original allocation epoch for execution and limit in (0,12]')
    base = d.options([])
    for field in (*prior.FIELDS, 'seed', 'stage2'):
        setattr(a, field, getattr(base, field))
    return a


def settings(a, tr, info, old):
    if sha(HERE/'PREREG-2E.md') != PREREG:
        raise ValueError('preregistration changed')
    a.fingerprint = tr.fingerprint
    shared = dict(seeds=list(SEEDS), site=3, layer=1, ple='native', donor=DIGESTS[1],
                  config=Q_CONFIG, index=Q_INDEX, data=tr.fingerprint, kernels=info, rows=d.ROWS,
                  parameters=d.PARAMETERS, permutation_seed=193,
                  **{k:getattr(a,k) for k in prior.FIELDS})
    if any(old[k] != v for k,v in shared.items()):
        raise ValueError('2D and 2E model, training, kernels or corpus differ')
    spec = dict(phase='E', prereg=PREREG, prior=prior.DIGEST, order=[list(x) for x in ORDER],
                qwen_columns=4096, donor_columns=1024, donor_stride=5,
                code={p.name:sha(p) for p in HERE.glob('*.py')}, **shared)
    path = a.out/'spec.json'
    if path.exists() and read(path) != spec:
        raise ValueError('changed Phase E run, code, data or kernel signature')
    atomic_json(path, spec)
    a.signature, a.old = spec, old


def folder(a, seed, arm):
    return a.out/f'seed-{seed}'/arm


def reader_for(a, part, store, arm, training=None):
    opts = copy.copy(a)
    route = ROUTE[arm]
    if (a.seed, arm) == (311, CONTROL):
        opts.signature = a.old
        return loaded(part, store, CONTROL, a.prior/'ckpt/phaseD/seed-311', opts)
    path = folder(a, a.seed, arm)
    with (combined_factory() if arm != CONTROL else nullcontext()):
        if training is None:
            return loaded(part, store, route, path, opts)
        return train(part, store, *training, route, path, opts)


def receipt(a, arm, datasets, qa):
    path = folder(a, a.seed, arm)
    route = ROUTE[arm]
    imported = (a.seed,arm) == (311,CONTROL)
    files = [path/'qa-records.json', path/'qa.json']
    if not imported:
        files.append(path/(route+'.pt'))
    prior.check_qa(read(files[0]), qa, route)
    for label in ('confirm', 'screen'):
        data = datasets[label][0]
        array, record = path/(label+'-nll.npy'), path/(label+'-losses.json')
        values = np.load(array, mmap_mode='r')
        saved = read(record)
        if (values.shape != data.valid.shape or not np.isfinite(values).all()
                or saved['metadata'] != data.meta or saved['arm'] != arm
                or not np.array_equal(values.mean(1,dtype=np.float64), saved['means'])):
            raise ValueError('inconsistent evaluation '+str(array))
        files.extend([array, record])
    return dict(seed=a.seed, arm=arm, route=route, imported=imported, spec=sha(a.out/'spec.json'),
                files={f.name:sha(f) for f in files})


def evaluate_arm(a, part, store, datasets, sc, qa, gold, arm):
    path = folder(a, a.seed, arm)
    path.mkdir(parents=True, exist_ok=True)
    marker = path.parent/(arm+'.done.json')
    if marker.exists():
        if read(marker)['receipt'] != receipt(a, arm, datasets, qa):
            raise ValueError('arm receipt mismatch '+str(marker))
        return
    print('Starting', a.seed, arm, flush=True)
    reader = reader_for(a, part, store, arm, datasets['train'])
    for label in ('confirm', 'screen'):
        data, cache = datasets[label]
        values = d.score(a, part, store, data, cache, ROUTE[arm], reader)
        tmp = path/(label+'-nll.npy.tmp')
        with tmp.open('wb') as f:
            np.save(f, values)
        tmp.replace(path/(label+'-nll.npy'))
        atomic_json(path/(label+'-losses.json'), dict(arm=arm, metadata=data.meta,
                    means=values.mean(1, dtype=np.float64).tolist()))
        print('Evaluated', a.seed, arm, label, values.size, flush=True)
    qa_arm(part, store, sc, qa, ROUTE[arm], reader, path, a.qa_count, a.qa_batch,
           gold_cache=gold, em_limit=a.em_limit, guard=a.guard)
    atomic_json(marker, dict(receipt=receipt(a,arm,datasets,qa), finished=time.time()))


def public_names(summary):
    names = {v:k for k,v in ROUTE.items()}
    for entry in summary.values():
        entry['arms'] = {names[k]:v for k,v in entry['arms'].items()}
        entry['paired'] = {' minus '.join(names[x] for x in k.split(' minus ')):v
                           for k,v in entry['paired'].items()}
    return summary


def combined_results(a, datasets, arms):
    for label in ('confirm', 'screen'):
        data = datasets[label][0]
        losses = {ROUTE[k]:read(folder(a,311,k)/(label+'-losses.json'))['means'] for k in arms}
        result = public_names(summarize(data.meta, losses))
        atomic_json(a.out/(label+'-nll.json'), result)
        if label == 'confirm':
            old = read(a.prior/'final/phaseD/seed-311/losses.json')['losses'][CONTROL]
            drift = np.asarray(losses[CONTROL])-old
            past = read(a.prior/'final/phaseD/seed-311/qa-records.json')
            current = read(folder(a,311,CONTROL)/'qa-records.json')
            qa_drift = {m:float(np.mean([new['arms'][CONTROL][m]-prev['arms'][CONTROL][m]
                        for new,prev in zip(current,past,strict=True)])) for m in prior.METRICS}
            atomic_json(a.out/'control-drift.json', dict(mean_delta_nll=float(drift.mean()),
                        max_abs_window_delta=float(np.abs(drift).max()), exact=bool((drift==0).all()),
                        qa_mean_deltas=qa_drift))
            point = result['all']['paired'][PRIMARY]
            decision = dict(split=label, seed=311, comparison=PRIMARY, labels=int(data.valid.size),
                            documents=result['all']['documents'], success=point['ci95_delta_nll'][1]<0,
                            **point)
            dest = a.out/'primary.json'
            if dest.exists() and read(dest) != decision:
                raise ValueError('primary changed')
            atomic_json(dest, decision)
    rows = read(folder(a,311,REAL)/'qa-records.json')
    for arm in arms[1:]:
        for r,s in zip(rows,read(folder(a,311,arm)/'qa-records.json'),strict=True):
            r['arms'].update(s['arms'])
    atomic_json(a.out/'combined-qa.json', public_names(qa_summary(rows)))


def historical(a, confirm):
    by_seed, questions = [], []
    for seed in SEEDS:
        old, new = a.prior/f'final/phaseD/seed-{seed}', folder(a,seed,CONTROL)
        losses = {d.REAL:read(old/'losses.json')['losses'][d.REAL],
                  CONTROL:read(new/'confirm-losses.json')['means']}
        by_seed.append(losses)
        rows = read(new/'qa-records.json')
        for r,s in zip(rows,read(old/'qa-records.json'),strict=True):
            r['arms'][d.REAL] = s['arms'][d.REAL]
        questions.append(rows)
        atomic_json(new.parent/'historical-nll.json', summarize(confirm.meta, losses))
        atomic_json(new.parent/'historical-qa.json', qa_summary(rows))
    means = {k:np.mean([x[k] for x in by_seed],axis=0) for k in (d.REAL,CONTROL)}
    atomic_json(a.out/'two-seed-nll.json', summarize(confirm.meta,means))
    for r,s in zip(*questions, strict=True):
        r['arms'] = {k:{m:(r['arms'][k][m]+s['arms'][k][m])/2 for m in prior.METRICS}
                     for k in (d.REAL,CONTROL)}
    atomic_json(a.out/'two-seed-qa.json', qa_summary(questions[0]))


def fit(a, part, store, datasets, sc, qa):
    gold = {}
    for seed, arm in ORDER:
        opts = copy.copy(a)
        opts.seed = seed
        a.guard()
        evaluate_arm(opts,part,store,datasets,sc,qa,gold,arm)
        if (seed,arm) == (311,CONTROL):
            combined_results(a,datasets,[REAL,CONTROL])
        elif arm == PERM:
            combined_results(a,datasets,[REAL,CONTROL,PERM])
    historical(a,datasets['confirm'][0])


class ReplayLimit(Exception):
    pass


def replay(a, part, store, confirm, refs):
    start = time.monotonic()
    opts = copy.copy(a)
    opts.seed = 311
    def check():
        a.guard()
        if time.monotonic()-start >= 180:
            raise ReplayLimit
    opts.guard = check
    ii = d.subset(len(confirm), a.batch)
    sample = View(confirm,ii)
    fast, reference = {}, {}
    with dispatch(refs) as calls:
        for arm in (REAL,CONTROL):
            check()
            reader = reader_for(opts,part,store,arm)
            ref = d.score(opts,part,store,sample,None,ROUTE[arm],reader)
            del reader
            values = np.load(folder(a,311,arm)/'confirm-nll.npy',mmap_mode='r')[ii]
            fast[arm] = values.mean(1,dtype=np.float64)
            reference[arm] = ref.mean(1,dtype=np.float64)
    check()
    expected = 2*(len(ii)//a.batch)*sum(hasattr(b,'linear_attn') for b in part.text.layers)
    if expected <= 0 or any(calls[k]!=expected for k in NAMES):
        raise RuntimeError('reference replay dispatch mismatch')
    f,r = [float((scores[REAL]-scores[CONTROL]).mean()) for scores in (fast,reference)]
    atomic_json(a.out/'reference.json',dict(indices=ii.tolist(),labels=int(sample.valid.size),
                calls=calls,fast_delta_nll=f,reference_delta_nll=r,reference_minus_fast=r-f,
                same_sign=bool(np.sign(f)==np.sign(r)),seed=311,comparison=PRIMARY,
                elapsed_seconds=time.monotonic()-start))


def run(a, part, tables, splits, sc, qa, report, refs):
    store, datasets = d.prepare(a,part,tables,splits,report,refs)
    reader = make_combined(part,store,d.REAL,a.rank,center=False,matched=True)
    if sum(p.numel() for p in reader.parameters() if p.requires_grad) != d.PARAMETERS:
        raise ValueError('wrong combined parameter count')
    del reader
    fit(a,part,store,datasets,sc,qa)
    a.guard()
    try:
        replay(a,part,store,datasets['confirm'][0],refs)
    except ReplayLimit:
        atomic_json(a.out/'reference.json',dict(skipped='three minute allowance exhausted'))
    a.guard()
    atomic_json(a.out/'complete.json',dict(phase='E',finished=time.time(),
                replay='skipped' not in read(a.out/'reference.json')))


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
    old = prior.verify(a.prior,splits,qa)
    meta = read(a.data/'manifest.json')
    if sha(q)!=meta['q_sha'] or sha(d)!=meta['d_sha']:
        raise ValueError('wrong tokenizers')
    tables = Tables(a.donor,'1')
    if not a.execute:
        print('Phase E CPU preflight only')
        return
    if torch.cuda.device_count()!=1 or not torch.cuda.is_bf16_supported():
        raise RuntimeError('one dedicated BF16 GPU required')
    info = versions()
    tr = splits[0]
    settings(a,tr,info,old)
    if (a.out/'complete.json').exists():
        print('Phase E already complete')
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
