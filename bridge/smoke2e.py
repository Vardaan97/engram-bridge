"""End-to-end CPU miniature. No Hub, GPU, benchmark scores or real weights."""
import contextlib
import copy
import io
from pathlib import Path
import tempfile
import time
from unittest.mock import patch

import numpy as np
import torch

import experiment
from early2c import EarlyPartition
from experiment import atomic_json, sha, summarize, train
from kernels2c import reference_functions, verified
from memory import Reader
import phase2d as d
import phase2e as e
from phases import Budget, StopRequested
from qwen import tiny
from smoke import Bytes
from smoke2d import fixture, bitcheck


def reject(fn):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError('invalid input accepted')


def miniature(root):
    torch.set_num_threads(2)
    a = e.options(['--out',str(root/'E'),'--cache-dir',str(root/'cache'),'--prior',str(root/'prior')])
    assert (a.exact_tokens,a.anchor,a.recompute,a.chunk,a.batch,a.limit_usd) == (6000000,.05,4,128,16,12)
    assert e.ORDER == ((311,e.REAL),(311,e.CONTROL),(311,e.PERM),(457,e.CONTROL))
    for args in (['--limit-usd','12.01'],['--limit-usd','nan'],['--execute'],['--seed','71']):
        with contextlib.redirect_stderr(io.StringIO()):
            try:
                e.options(args)
                raise AssertionError('bad CLI accepted')
            except SystemExit as err:
                assert err.code == 2
    assert len(d.subset(3220,16))==256 and sha(e.HERE/'PREREG-2E.md')==e.PREREG
    print('PASS locked CLI, order, preregistration, budget and reference subset')
    tables,splits,qa = fixture(root)
    rows = bitcheck(tables,splits)
    model = tiny().bfloat16()
    model.config.indexer_budget = 256
    part = EarlyPartition(model,3)
    a.out.mkdir()
    a.batch,a.cache_batch,a.rank,a.chunk,a.exact_tokens = 4,4,4,16,136
    a.qa_count,a.em_limit,a.qa_batch = 2,2,2
    a.guard = Budget(a.out,time.time(),0,5)
    params = sum(p.numel() for p in Reader(32,4,tables.wkv()).parameters())

    def mini_reader(*args,**kw):
        if kw.get('control_dim')==5120:
            kw['control_dim']=16
        return Reader(*args,**kw)

    with patch.object(d,'ROWS',rows),patch.object(d,'PARAMETERS',params),patch('experiment.Reader',mini_reader):
        check_run(a,part,tables,splits,qa)


def check_run(a,part,tables,splits,qa):
    tr,_,confirm = splits
    info = {'fixture':True}
    old = copy.copy(a)
    old.out = a.prior/'final/phaseD'
    old.out.mkdir(parents=True)
    d.settings(old,tr,info)
    e.settings(a,tr,info,old.signature)
    reject(lambda:e.settings(a,tr,{'changed':True},old.signature))
    with patch.object(e,'PREREG','bad'):
        reject(lambda:e.settings(a,tr,info,old.signature))
    # A finished Phase D checkpoint in a distinct directory and signature.
    source = a.prior/'ckpt/phaseD/seed-311'
    source.mkdir(parents=True)
    train(part,tables,tr,None,d.CONTROL,source,old)
    checksum = sha(source/'qwen-only.pt')
    for seed in e.SEEDS:
        f = old.out/f'seed-{seed}'
        f.mkdir()
        atomic_json(f/'losses.json',dict(metadata=confirm.meta,losses={
            d.REAL:(np.arange(len(confirm))/10+seed/100).tolist(),d.CONTROL:[1.]*len(confirm)}))
        atomic_json(f/'qa-records.json',[dict(id=q['id'],topic=q['title'],source=q['source'],
                    arms={d.REAL:dict(em=int(seed==311),gold_logp=-seed,gold_logp_per_token=-1.),
                          d.CONTROL:dict(em=0,gold_logp=-1.,gold_logp_per_token=-1.)}) for q in qa])
    print('PASS distinct 2D import, 2E spec and preregistration protections')
    guard = a.guard
    real = e.folder(a,311,e.REAL)
    pending = e.folder(a,311,e.PERM)/'stitched-permuted.pt'
    def interrupt():
        if pending.exists():
            (a.out/'STOP').touch()
        guard()
    def run():
        part.site = 3
        windows = [torch.tensor(tr.ids[i:i+1,:-1],dtype=torch.long) for i in range(3)]
        with verified(part,windows,a.out,{},a.guard,reference_functions()) as gate:
            e.run(a,part,tables,splits,Bytes(),qa,*gate)
    factory = experiment.make_reader
    a.guard = interrupt
    try:
        run()
        raise AssertionError('STOP ignored')
    except StopRequested:
        pass
    assert experiment.make_reader is factory
    assert not (a.out/'seed-457').exists() and len(list(a.out.glob('seed-*/*.done.json')))==2
    primary = e.read(a.out/'primary.json')
    assert primary['labels']==confirm.valid.size and primary['seed']==311
    assert primary['success']==(primary['ci95_delta_nll'][1]<0)
    assert not (a.out/'two-seed-nll.json').exists()
    receipt = real.parent/'combined-real.done.json'
    stamp = receipt.read_bytes(),pending.stat().st_mtime_ns
    (a.out/'STOP').unlink()
    a.guard = guard
    run()
    assert stamp == (receipt.read_bytes(),pending.stat().st_mtime_ns)
    assert sha(source/'qwen-only.pt') == checksum and experiment.make_reader is factory
    assert e.read(a.out/'parity.json')['passed']
    assert len(list(a.out.glob('seed-*/*/*.pt')))==3
    assert len(list(a.out.glob('seed-*/*.done.json')))==4
    assert e.read(a.out/'primary.json') == primary and e.read(a.out/'complete.json')['replay']
    print('PASS early primary, STOP at third arm, skip receipts, checkpoint resume, imported control unchanged')
    means = {}
    for seed,arm in e.ORDER:
        opts = copy.copy(a)
        opts.seed = seed
        reader = e.reader_for(opts,part,tables,arm)
        for label,data in [('screen',splits[1]),('confirm',confirm)]:
            raw = d.score(opts,part,tables,data,None,e.ROUTE[arm],reader)
            values = np.load(e.folder(a,seed,arm)/(label+'-nll.npy'))
            assert np.array_equal(raw,values)
            if label=='confirm':
                means[seed,arm] = raw.mean(1,dtype=np.float64)
    full = e.read(a.out/'confirm-nll.json')
    for second in (e.PERM,e.CONTROL):
        pair = e.REAL+' minus '+second
        direct = summarize(confirm.meta,{d.REAL:means[311,e.REAL],e.ROUTE[second]:means[311,second]})
        for key in direct:
            assert full[key]['paired'][pair] == direct[key]['paired'][d.REAL+' minus '+e.ROUTE[second]]
    assert primary['delta_nll']==full['all']['paired'][e.PRIMARY]['delta_nll']
    orig = [e.read(old.out/f'seed-{s}/losses.json')['losses'][d.REAL] for s in e.SEEDS]
    expected = summarize(confirm.meta,{d.REAL:np.mean(orig,axis=0),
        e.CONTROL:np.mean([means[s,e.CONTROL] for s in e.SEEDS],axis=0)})
    assert e.read(a.out/'two-seed-nll.json')==expected
    assert e.read(a.out/'two-seed-qa.json')['all']['arms'][d.REAL]['gold_logp']==-384.
    qa_summary = e.read(a.out/'combined-qa.json')['all']
    assert qa_summary['em_n']==2 and e.REAL+' minus '+e.PERM in qa_summary['paired']
    replay = e.read(a.out/'reference.json')
    assert replay['reference_minus_fast']==0 and replay['same_sign'] and replay['comparison']==e.PRIMARY
    assert e.read(a.out/'control-drift.json')['exact'] is False
    with patch.object(e.time,'monotonic',side_effect=[0.,181.]):
        try:
            e.replay(a,part,tables,confirm,reference_functions())
            raise AssertionError('expired reference replay continued')
        except e.ReplayLimit:
            pass
    print('PASS three-minute replay limit')
    print('PASS raw address replay, both splits, all strata, matched bootstrap, historical means and QA, reference dispatch')
    bad = real/'confirm-nll.npy'
    data = np.load(bad)
    data[0,0] += 1
    np.save(bad,data)
    datasets = dict(confirm=(confirm,None),screen=(splits[1],None))
    reject(lambda:e.receipt(a,e.REAL,datasets,qa))
    ckpt = real/'stitched.pt'
    saved = torch.load(ckpt,map_location='cpu',weights_only=True)
    saved['signature']['model'] = old.signature
    torch.save(saved,ckpt)
    reject(lambda:e.reader_for(a,part,tables,e.REAL))
    assert experiment.make_reader is factory
    print('PASS damaged score and foreign checkpoint rejected, factory restored after exception')


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as tmp:
        miniature(Path(tmp))
