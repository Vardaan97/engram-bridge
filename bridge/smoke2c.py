"""Offline CPU fixture. No models, network, CUDA devices or real tables required."""
from copy import copy
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace
import json
import tempfile
import time

import numpy as np
import torch

from address import Layout
from dense2c import Dense, plan
from donors import Tables
from early2c import EarlyPartition, SiteCache
from experiment import Data, atomic_json, make_reader, sha
from kernels2c import verified, reference_functions
from phase_cache import build, screen_split
from phase2c import screen_sites, SITES
from phase_eval import evaluate_arm
from phases import Budget, StopRequested
from qwen import tiny
from smoke import FixtureStore, Bytes


def check(root):
    torch.set_num_threads(2)
    torch.manual_seed(72)
    rng = np.random.default_rng(777)
    fixture = FixtureStore(root)
    layout = Layout()
    # Fit the same affine map and XOR algorithm to the miniature memmap.
    layout.mod[:] = 43
    layout.mod[0] = 42
    layout.offset = np.cumsum(layout.mod)-layout.mod
    layout.a[:] = 13
    layout.b = np.arange(24)
    tables = Tables.__new__(Tables)
    tables.parts = [(layout, fixture.store)]
    tables.wkv = fixture.wkv
    tables.gate_product = lambda: torch.arange(64).reshape(4, 16).float()/32
    for split, n in (('train', 9), ('eval', 12)):
        ids = rng.integers(0, 500, size=(n, 17), dtype=np.int32)
        win = rng.integers(0, 99092, size=(n, 16, 4), dtype=np.int32)
        win[:, :3] = 2
        np.save(root/f'{split}.ids.npy', ids)
        np.save(root/f'{split}.win.npy', win)
        np.save(root/f'{split}.valid.npy', rng.random((n, 16)) > .12)
        atomic_json(root/f'{split}.json', [dict(domain='hi' if i%2 else 'external_en', doc=split+str(i))
                                          for i in range(n)])
    atomic_json(root/'manifest.json', dict(files={p.name: sha(p) for p in root.glob('*.npy')}))
    tr = Data(root, 'train')
    ev, _ = screen_split(Data(root, 'eval'), cap=3)
    out = root/'C'
    out.mkdir()
    guard = Budget(out, time.time(), 0, 5)
    indices, views = plan(layout, (tr, ev), guard)
    dense = Dense(tables, indices, 'cpu', guard, block=127)
    for d, v in zip((tr, ev), views):
        for perm in (False, True):
            ii = [2, 0, 2, 1]
            expected = tables.read(d.win[ii], perm, 'cpu')
            actual = dense.read(v.win[ii], perm, 'cpu')
            assert torch.equal(expected.view(torch.uint16), actual.view(torch.uint16))
    print('PASS packed dense vs FP8 memmap bitwise, both arms, scales, shuffled duplicates')
    model = tiny().bfloat16()
    model.config.indexer_budget = 256
    part = EarlyPartition(model, 7)
    ids = torch.tensor(tr.ids[:2, :-1], dtype=torch.long)
    ref, conv = reference_functions()
    windows = [ids[:1], ids[1:]]
    def bad(*args, **kwargs):
        y, state = ref(*args, **kwargs)
        return y.neg(), state

    def bad_backward(*args, **kwargs):
        y, state = ref(*args, **kwargs)
        if y.shape[1] == 37 and y.requires_grad:
            y.register_hook(torch.neg)
        return y, state

    for alternative, reason in ((bad, 'y parity failed at T=256'), (bad_backward, 'dx parity failed at T=37')):
        try:
            with verified(part, windows, out, {}, guard, (alternative, conv)):
                raise AssertionError('bad kernels accepted')
        except RuntimeError as error:
            assert reason in str(error), error
        assert json.loads((out/'parity.json').read_text())['passed'] is False
    print('PASS rejects bad forward and backward-only corruption at T=37')
    a = SimpleNamespace(out=out, guard=guard, cache_dir=root/'cache', signature=dict(test=1),
                        seed=71, lr=.0005, rank=4, batch=4, accum=1, chunk=16, anchor=.05,
                        center=False, matched=True, stage2=True, cache_batch=4, exact_tokens=136,
                        qa_count=2, em_limit=1, qa_batch=2, eval_every=2500000, taps=(3, 5, 7))
    qa = [dict(id='x', source='squad', title='toy', question='2+2?', answers=['4']),
          dict(id='y', source='nq_open', title='', question='where is X?', answers=['48'])]

    def run(opts, data, test_windows):
        part.site = max(SITES)
        with verified(part, test_windows, out, {'cpu_fixture': True}, opts.guard, (ref, conv)) as gate:
            screen_sites(opts, part, tables, data, ev, Bytes(), qa, *gate)

    # Exercise production sequence and batch sizes with a tiny frozen model.
    large = copy(tr)
    large.ids = rng.integers(0, 500, size=(16, 257), dtype=np.int32)
    large.win = rng.integers(0, 99092, size=(16, 256, 4), dtype=np.int32)
    large.valid = np.ones((16, 256), dtype=bool)
    opts = copy(a)
    opts.batch, opts.chunk = 16, 128
    big_windows = [torch.tensor(large.ids[:1, :-1], dtype=torch.long)]

    # Reverse only the fast suffix's upstream derivative, preserving its norm.
    original = part.suffix
    def corrupt_suffix(*args, **kwargs):
        y = original(*args, **kwargs)
        if y.requires_grad:
            if corrupt_suffix.seen:
                y.register_hook(torch.neg)
            corrupt_suffix.seen = True
        return y
    corrupt_suffix.seen = False
    with patch.object(part, 'suffix', corrupt_suffix):
        try:
            run(opts, large, big_windows)
            raise AssertionError('bad suffix derivative accepted')
        except RuntimeError as error:
            assert 'suffix gradient parity failed' in str(error), error
    report = json.loads((out/'parity.json').read_text())
    assert not report['passed'] and report['suffix_gradient']['cos'] < -.99
    assert not (out/'dense.json').exists() and not a.cache_dir.exists()
    print('PASS reversed suffix gradient rejected before packing')

    with patch('phase2c.token_losses', side_effect=torch.OutOfMemoryError('fixture OOM')):
        try:
            run(a, tr, windows)
            raise AssertionError('OOM ignored')
        except RuntimeError as error:
            assert 'memory canary failed before cache: fixture OOM' in str(error), error
    report = json.loads((out/'parity.json').read_text())
    assert not report['passed'] and report['memory_canary']['error'] == 'fixture OOM'
    assert (out/'dense.json').exists() and not a.cache_dir.exists()
    print('PASS simulated OOM after packing aborts before cache')

    with patch('phase2c.build', side_effect=StopRequested('reached cache')) as cache_build:
        try:
            run(opts, large, big_windows)
        except StopRequested as error:
            assert str(error) == 'reached cache'
        cache_build.assert_called_once()
    report = json.loads((out/'parity.json').read_text())
    assert report['passed'] and report['logits_passed'] and part.site == max(SITES)
    assert [(r['batch'], r['length']) for r in report['linear_attn']] == [(2, 256), (2, 37)]
    assert all(r[k]['rel_l2'] == 0 for r in report['linear_attn'] for k in ('y', 'dx'))
    grad, step = report['suffix_gradient'], report['memory_canary']
    assert (grad['batch'], grad['length'], grad['recompute'], grad['norm_ratio']) == (1, 256, 4, 1.)
    assert (step['batch'], step['length'], step['chunk']) == (16, 256, 128)
    assert step['grad_norm'] > 0 and step['peak_gib'] is None
    print('PASS CPU stand-ins, BF16 layer y/dx, suffix gradient and B16 T256 chunk128 reader step')
    caches = build(part, tr, SITES, a.cache_dir, a.signature, guard, batch=4)
    part.site = 1
    block_input = SiteCache(caches[1], tr).get([0, 1])
    assert torch.equal(part.prefix(ids).state, block_input.state)
    assert torch.equal(part.suffix(block_input), caches[1].stock([0, 1]))

    def perturb(x, f, v, bypass=False):
        return x + x.new_tensor(.035)
    with part.hook(perturb):
        native = part.model(ids, use_cache=False).logits
    assert torch.equal(native, part.logits(ids, perturb))
    grads = []
    for interval in (0, 4):
        part.recompute = interval
        h = part.prefix(ids)
        h.state.requires_grad_(True)
        part.suffix(h).float().square().mean().backward()
        grads.append(h.state.grad)
    assert torch.equal(*grads) and grads[0].abs().max() > 0
    print('PASS nonzero reader before native PLE, stock cache, checkpointed suffix gradients')
    partial = out/'L1-site1/stitched-permuted.pt'
    def interrupt():
        # Quit between the final optimizer checkpoint and its evaluation.
        if partial.exists():
            (out/'STOP').touch()
        guard()
    a.guard = interrupt
    try:
        run(a, tr, windows)
        raise AssertionError('STOP ignored')
    except StopRequested:
        pass
    done = out/'L1-site1/stitched.done.json'
    stamp = done.read_bytes()
    partial_stamp = partial.stat().st_mtime_ns
    assert not (out/'L1-site1/stitched-permuted.done.json').exists()
    assert not (out/'selection.json').exists()
    (out/'STOP').unlink()
    a.guard = guard
    run(a, tr, windows)
    assert stamp == done.read_bytes()
    assert partial_stamp == partial.stat().st_mtime_ns
    print('PASS resume skipped completed arm, restored pending optimizer checkpoint and evaluated it')
    pairs = json.loads((out/'pairs.json').read_text())
    assert [r['site'] for r in pairs] == list(SITES)
    assert json.loads((out/'selection.json').read_text()) == min(pairs, key=lambda r:r['external_delta'])
    assert SITES == (3, 1, 7)
    eval_cache = build(part, ev, SITES, a.cache_dir, a.signature, guard, batch=4)
    for row in pairs:
        s = part.site = row['site']
        folder = out/f'L1-site{s}'
        assert len(list(folder.glob('*.done.json'))) == 3
        assert (folder/'qa.json').exists()
        key = 'stitched minus address-swap'
        assert row['external_swap'] == json.loads((folder/'nll.json').read_text())['out_of_source']['paired'][key]
        assert key in json.loads((folder/'strata.json').read_text())['hard_out_of_source']
        # Replay with the trained real reader and raw histories via the original memmap.
        reader = make_reader(part, tables, 'stitched', a.rank)
        reader.load_state_dict(torch.load(folder/'stitched.pt', weights_only=True)['reader'])
        replay = root/f'memmap-{s}'
        evaluate_arm(part, tables, ev, SiteCache(eval_cache[s], ev), 'stitched-permuted',
                     reader.eval(), replay, a)
        assert np.array_equal(np.load(folder/'address-swap-nll.npy'),
                              np.load(replay/'stitched-permuted-nll.npy'))
        assert np.array_equal(np.load(folder/'stock-nll.npy'), np.load(out/'L1-site1/stock-nll.npy'))
    assert (out/'complete.json').exists() and not (out/'without-ple').exists()
    try:
        Budget(out, time.time()-3601, 0, 5)()
        raise AssertionError('expired budget accepted')
    except StopRequested:
        pass
    print('PASS swap token losses bitwise identical to original memmap replay at all three sites')
    print('PASS sites 3/1/7 all arms, identical stock, QA, selection, STOP/resume and expired budget')


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as tmp:
        check(Path(tmp))
