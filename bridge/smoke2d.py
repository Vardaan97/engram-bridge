"""Offline miniature of the complete locked sequence, using reference CPU stand-ins."""
import contextlib
import io
from pathlib import Path
import tempfile
import time
from unittest.mock import patch

import numpy as np
import torch

from address import Layout
from dense2c import Dense, plan
from donors import Tables
from early2c import EarlyPartition
from experiment import Data, atomic_json, loaded, sha, summarize
from kernels2c import reference_functions, verified
from memory import Reader
import phase2d as d
from phase_cache import screen_split
from phases import Budget, StopRequested
from qwen import tiny
from smoke import Bytes, FixtureStore


def fixture(root):
    torch.manual_seed(11)
    fixture = FixtureStore(root)
    layout = Layout(1)
    layout.mod[:] = 43
    layout.mod[0] = 42
    layout.offset = np.cumsum(layout.mod)-layout.mod
    layout.a[:] = 13
    layout.b = np.arange(24)
    tables = Tables.__new__(Tables)
    tables.parts = [(layout, fixture.store)]
    tables.wkv = fixture.wkv
    tables.gate_product = lambda: torch.ones(4,16)
    rng = np.random.default_rng(222)
    for label,n in [('train',9),('eval',30)]:
        np.save(root/f'{label}.ids.npy',rng.integers(0,500,(n,17),dtype=np.int32))
        np.save(root/f'{label}.win.npy',rng.integers(0,99092,(n,16,4),dtype=np.int32))
        np.save(root/f'{label}.valid.npy',rng.random((n,16))>.12)
        domains = ['hi','code','external_en','external_hi','external_code','en']
        atomic_json(root/f'{label}.json',[dict(domain=domains[i%6],doc=label+str(i%6)+'-'+str((i//6)//2))
                                          for i in range(n)])
    atomic_json(root/'manifest.json',dict(files={p.name:sha(p) for p in root.glob('*.npy')}))
    splits = (Data(root,'train'), *screen_split(Data(root,'eval'),cap=1))
    qa = [dict(id='x',source='squad',title='toy',question='2+2?',answers=['4']),
          dict(id='y',source='nq_open',title='',question='where?',answers=['48'])]
    return tables, splits, qa


def bitcheck(tables, splits):
    ids,views = plan(tables.parts[0][0],splits,lambda:None)
    dense = Dense(tables,ids,'cpu',lambda:None,block=103)
    for name,data,view in zip(('train','screen','confirm'),splits,views):
        for perm in (False, True):
            for i in range(0,len(data),4):
                expected = tables.read(data.win[i:i+4],perm,'cpu')
                actual = dense.read(view.win[i:i+4],perm,'cpu')
                assert torch.equal(expected.view(torch.uint16),actual.view(torch.uint16))
        print('PASS',name,'both dense maps equal synthetic FP8 memmap bit for bit')
    return len(ids)


def check(root):
    torch.set_num_threads(2)
    a = d.options(['--out',str(root/'D'),'--cache-dir',str(root/'cache')])
    assert a.exact_tokens == 6000000 and d.SEEDS == (311,457) and a.em_limit == 512
    ii = d.subset(3220,16)
    assert len(np.unique(ii)) == 256 and ii[0]==0 and ii[-1]==3215
    for args in (['--limit-usd','22.01'],['--limit-usd','nan'],['--execute'],['--seed','71']):
        with contextlib.redirect_stderr(io.StringIO()):
            try:
                d.options(args)
                raise AssertionError('bad CLI accepted')
            except SystemExit as exc:
                assert exc.code==2
    for control in (False,True):
        with torch.device('meta'):
            reader = Reader(2048,128,None if control else torch.empty(25600,6144),
                            qk=None if control else torch.empty(4,5120),qwen_only=control,
                            control_dim=5120 if control else None)
        assert sum(p.numel() for p in reader.parameters()) == 14155784
    print('PASS production geometry and equal 14,155,784 parameters, fixed seeds, replay indices and cap')
    tables,splits,qa = fixture(root)
    rows = bitcheck(tables,splits)
    model = tiny().bfloat16()
    model.config.indexer_budget = 256
    part = EarlyPartition(model,3)
    a.out.mkdir()
    a.batch,a.cache_batch,a.rank,a.chunk,a.exact_tokens = 4,4,4,16,136
    a.qa_count,a.em_limit,a.qa_batch = 2,2,2
    guard = Budget(a.out,time.time(),0,5)
    d.settings(a,splits[0],{'fixture':True})
    try:
        d.settings(a,splits[0],{'changed':True})
        raise AssertionError('kernel change accepted')
    except ValueError:
        pass
    d.settings(a,splits[0],{'fixture':True})
    print('PASS Phase D signature rejects kernel changes')
    folder = a.out/'seed-311'
    pending = folder/'stitched-permuted.pt'
    def interrupt():
        if pending.exists():
            (a.out/'STOP').touch()
        guard()
    def mini_reader(*args,**kw):
        if kw.get('control_dim')==5120:
            kw['control_dim']=16
        return Reader(*args,**kw)
    def run():
        part.site = 3
        windows = [torch.tensor(splits[0].ids[i:i+1,:-1],dtype=torch.long) for i in range(3)]
        with verified(part,windows,a.out,{},a.guard,reference_functions()) as gate:
            d.run(a,part,tables,splits,Bytes(),qa,*gate)
    params = sum(p.numel() for p in Reader(32,4,tables.wkv()).parameters())
    with patch.object(d,'ROWS',rows),patch.object(d,'PARAMETERS',params),patch('experiment.Reader',mini_reader):
        a.guard = interrupt
        try:
            run()
            raise AssertionError('STOP ignored')
        except StopRequested:
            pass
        receipt = folder/'stitched.done.json'
        stamp = receipt.read_bytes(),pending.stat().st_mtime_ns
        assert not (folder/'stitched-permuted.done.json').exists()
        assert not (a.out/'primary.json').exists() and not (a.out/'seed-457').exists()
        (a.out/'STOP').unlink()
        a.guard = guard
        run()
        assert stamp == (receipt.read_bytes(),pending.stat().st_mtime_ns)
        assert d.read(a.out/'parity.json')['passed']
        assert len(list(a.out.glob('seed-*/*.pt'))) == 5
        assert len(list(a.out.glob('seed-*/*.done.json'))) == 7
        assert not (a.out/'seed-457/qwen-only.pt').exists()
        assert (a.out/'complete.json').exists()
        print('PASS STOP between checkpoint and eval, original receipt and optimizer untouched on resume')
        for seed in d.SEEDS:
            a.seed = seed
            f = a.out/f'seed-{seed}'
            real = loaded(part,tables,d.REAL,f,a)
            # Original raw histories, no fast cache or packed rows.
            for label, data, path in [('screen',splits[1],a.out/'screen'/f.name),('confirm',splits[2],f)]:
                raw = d.score(a,part,tables,data,None,d.SWAP,real)
                assert np.array_equal(raw,np.load(path/'address-swap-nll.npy'))
                assert len(d.read(path/'losses.json')['metadata'])==len(data)
        print('PASS both seeds and splits, per-token swaps match independent raw address replay')
    assert (a.cache_dir/'screen/eval/manifest.json').exists()
    assert (a.cache_dir/'confirm/eval/manifest.json').exists()
    for rootdir in [a.out,a.out/'screen']:
        x,y = [d.read(rootdir/f'seed-{seed}'/'losses.json') for seed in d.SEEDS]
        means = {k:np.mean([x['losses'][k],y['losses'][k]],axis=0) for k in (d.REAL,d.PERM)}
        expected = summarize(x['metadata'],means)['all']['paired'][d.PAIR]
        actual = d.read(rootdir/'two-seed-nll.json')['all']
        assert expected==actual['paired'][d.PAIR]
        assert 'stitched minus qwen-only' not in actual['paired']
        assert 'stitched minus address-swap' in actual['paired']
    primary = d.read(a.out/'primary.json')
    assert primary['labels']==splits[2].valid.size
    assert primary['success']==(primary['ci95_delta_nll'][1]<0)
    assert primary['delta_nll']==d.read(a.out/'two-seed-nll.json')['all']['paired'][d.PAIR]['delta_nll']
    replay = d.read(a.out/'reference.json')
    assert replay['reference_minus_fast']==0 and replay['same_sign']
    assert d.read(a.out/'two-seed-qa.json')['all']['em_n']==2
    assert d.read(a.out/'two-seed-em128.json')['all']['em_n']==2
    assert 'stitched minus qwen-only' in d.read(folder/'nll.json')['all']['paired']
    print('PASS five fits, two-seed record means before bootstrap, paired control, reused QA, reference replay')


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as tmp:
        check(Path(tmp))
