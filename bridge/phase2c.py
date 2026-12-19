"""Early-site screening only. Separate entrypoint to preserve 2A/B resume signatures."""
import argparse
import os
import copy
import json
import math
from pathlib import Path
import time

import torch
import transformers
from address import Sidecar
from dense2c import Dense, plan
from donors import Tables, DIGESTS
from early2c import BeforePLE, EarlyPartition, SiteCache
from experiment import Data, atomic_json, inputs as reader_inputs, make_reader, sha, token_losses
from kernels2c import SUFFIX_LIMITS, dispatch, vector_metrics, verified, versions
from phase_cache import build, screen_split
from phases import Budget, StopRequested, fit_pair
from run import check_qwen, Q_CONFIG, Q_INDEX

SITES = tuple(int(x) for x in os.environ.get('PHASE2C_SITES','3,1,7').split(','))  # post-PLE site 3 first; env override for replication runs
PAIR = 'stitched minus stitched-permuted'
HERE = Path(__file__).resolve().parent


def options(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--data', type=Path, default=Path(os.environ.get('ENGRAM_BRIDGE_ROOT', '/data')) / 'engram/data/phase2')
    p.add_argument('--qwen', type=Path, default=Path(os.environ.get('ENGRAM_BRIDGE_ROOT', '/data')) / 'models/Qwen4-35B-A3B-BF16')
    p.add_argument('--donor', type=Path, default=Path(os.environ.get('ENGRAM_BRIDGE_ROOT', '/data')) / 'engram/dsv41-1214')
    p.add_argument('--out', type=Path, default=Path(os.environ.get('ENGRAM_BRIDGE_ROOT', '/data')) / 'results/phaseC')
    p.add_argument('--cache-dir', type=Path, default=Path(os.environ.get('ENGRAM_BRIDGE_ROOT', '/data')) / 'engram/cache/phaseC')
    p.add_argument('--started', type=int)
    p.add_argument('--limit-usd', type=float, default=14.25)
    p.add_argument('--execute', action='store_true')
    a = p.parse_args(argv)
    if not 0 < a.limit_usd <= 14.25:
        p.error('process limit must be in (0,14.25] with collection reserve')
    if a.execute and (not a.started or not 0 < a.started <= time.time()+5):
        p.error('provide original allocation time')
    return a


def inputs(a):
    if transformers.__version__ != '5.24.1':
        raise RuntimeError('wrong Transformers version')
    check_qwen(a.qwen)
    q, d = a.qwen/'tokenizer-compat/tokenizer.json', a.donor/'tokenizer.json'
    meta = json.loads((a.data/'manifest.json').read_text())
    if meta != json.loads((HERE/'checks/phase2-manifest.json').read_text()) or meta['version'] != 3:
        raise ValueError('requires the clean Phase 2 split')
    if sha(q) != meta['q_sha'] or sha(d) != meta['d_sha'] or sha(a.data/'qa.json') != meta['files']['qa.json']:
        raise ValueError('wrong tokenizer or QA')
    tr = Data(a.data, 'train', math.ceil(a.exact_tokens/256))
    ev = Data(a.data, 'eval')
    screen, confirm = screen_split(ev)
    if tr.ids.shape[1] != 257 or ev.ids.shape[1] != 257:
        raise ValueError('expected 256-token windows and one next-token label')
    if (len(tr), len(screen), len(confirm)) != (7813, 396, 3220):
        raise ValueError('unexpected clean split sizes')
    if {r['doc'] for r in tr.meta} & {r['doc'] for r in ev.meta}:
        raise ValueError('overlapping documents')
    if not (a.donor/'sha256.txt').is_file():
        raise ValueError('no L1 receipt')
    store = Tables(a.donor, '1')
    qa = json.loads((a.data/'qa.json').read_text())
    print('Verified', a.exact_tokens, 'train', len(screen)*256, 'screen', len(qa), 'QA', flush=True)
    return tr, screen, store, q, d, qa


def settings(a, tr, info):
    spec = dict(phase='C', donor=DIGESTS[1], sites=list(SITES), ple='native/pre-block',
                config=Q_CONFIG, index=Q_INDEX, data=tr.fingerprint, kernels=info,
                code={p.name: sha(p) for p in HERE.glob('*.py')},
                **{k: getattr(a, k) for k in ('exact_tokens','seed','rank','lr','batch','accum',
                     'chunk','anchor','qa_count','qa_batch','em_limit','recompute','cache_batch')})
    path = a.out/'spec.json'
    if path.exists() and json.loads(path.read_text()) != spec:
        raise ValueError('changed run, kernel, data or code signature')
    atomic_json(path, spec)
    a.signature = spec


def prepare_dense(a, part, tables, tr, screen, report, refs):
    """Run under the verified fast dispatch, before opening either cache."""
    a.guard()
    part.site = 1
    window = torch.tensor(tr.ids[:1, :-1], dtype=torch.long)
    grad = backward_canary(part, window, refs)
    report['suffix_gradient'] = grad
    atomic_json(a.out/'parity.json', report)
    print('Site-1 suffix gradient', grad, flush=True)
    if (grad['cos'] < SUFFIX_LIMITS['min_cos'] or
            not SUFFIX_LIMITS['min_norm_ratio'] <= grad['norm_ratio'] <= SUFFIX_LIMITS['max_norm_ratio']):
        raise RuntimeError(f'site-1 suffix gradient parity failed: {grad}')
    a.guard()
    ids, (dense_train, dense_screen) = plan(tables.parts[0][0], (tr, screen), a.guard)
    if a.exact_tokens == 2000000 and len(ids) != 47078055:
        raise ValueError('address set no longer matches offline corpus audit')
    store = Dense(tables, ids, part.device, a.guard)
    atomic_json(a.out/'dense.json', dict(rows=len(ids), packed_bytes=store.packed.numel()))
    del ids
    a.guard()
    step = dict(site=1, batch=a.batch, length=tr.ids.shape[1]-1, chunk=a.chunk,
                recompute=part.recompute, peak_gib=None)
    report['memory_canary'] = step
    cuda = part.device.type == 'cuda'
    if cuda:
        torch.cuda.reset_peak_memory_stats(part.device)
    try:
        step.update(memory_canary(a, part, store, dense_train))
        if cuda:
            torch.cuda.synchronize(part.device)
    except StopRequested:
        raise
    except Exception as error:
        step['error'] = str(error)
        raise RuntimeError(f'site-1 memory canary failed before cache: {error}') from error
    finally:
        if cuda:
            step['peak_gib'] = torch.cuda.max_memory_allocated(part.device)/2**30
        print('Site-1 memory canary', step, flush=True)
        atomic_json(a.out/'parity.json', report)
    report['passed'] = True
    atomic_json(a.out/'parity.json', report)
    return store, dense_train, dense_screen


def screen_sites(a, part, tables, tr, screen, sc, qa, report, refs):
    store, dense_train, dense_screen = prepare_dense(a, part, tables, tr, screen, report, refs)
    a.guard()
    part.site = max(SITES)
    caches = [build(part, d, SITES, a.cache_dir, a.signature, a.guard, batch=a.cache_batch)
              for d in (tr, screen)]
    results = []
    for site in SITES:
        a.guard()
        part.site = site
        opts = copy.copy(a)
        opts.signature = dict(a.signature, site=site)
        folder = a.out/f'L1-site{site}'
        pair = [SiteCache(c[site], d) for c, d in zip(caches, (tr, screen))]
        result = fit_pair(opts, part, store, dense_train, dense_screen, pair, folder, sc, qa, {}, swap=True)
        external = result['out_of_source']['paired'][PAIR]
        scores = json.loads((folder/'qa.json').read_text())['all']['paired'][PAIR]
        row = dict(layer=1, site=site, seed=a.seed, external_delta=external['delta_nll'],
                   external=external, external_swap=result['out_of_source']['paired']['stitched minus address-swap'],
                   gold_logp=scores['gold_logp'], em=scores['em'])
        results.append(row)
        atomic_json(a.out/'pairs.json', results)
        print('Completed pair', row, flush=True)
    atomic_json(a.out/'selection.json', min(results, key=lambda r: r['external_delta']))
    atomic_json(a.out/'complete.json', dict(phase='C', finished=time.time()))


def backward_canary(part, ids, refs):
    """Compare the same site-1 input and upstream derivative through checkpoint replay."""
    if part.site != 1 or part.recompute != 4 or len(ids) != 1:
        raise ValueError('suffix parity requires site 1, recompute=4 and one window')
    dy = torch.randn((*ids.shape, part.cfg.hidden_size), device=part.device, dtype=torch.bfloat16,
                     generator=torch.Generator(device=part.device).manual_seed(71))

    def gradient(state):
        leaf = state.detach().clone().requires_grad_()
        # Reentrant checkpoints require backward() without an inputs argument.
        part.suffix(BeforePLE(leaf, ids)).backward(dy)
        return leaf.grad

    with dispatch(refs):
        state = part.prefix(ids).state
        reference = gradient(state)
    # Leaving the nested dispatch restores the fast bindings for forward and replay.
    return dict(site=1, batch=1, length=ids.shape[1], recompute=part.recompute,
                **vector_metrics(reference, gradient(state)))


def memory_canary(a, part, store, data):
    """Disposable first update with the packed dictionary resident and no disk cache."""
    if len(data) < a.batch:
        raise ValueError('short memory canary batch')
    torch.manual_seed(a.seed)
    reader = make_reader(part, store, 'stitched', a.rank, center=a.center, matched=a.matched)
    optimizer = torch.optim.AdamW(reader.parameters(), lr=a.lr)
    batch = slice(0, a.batch)
    ids = torch.tensor(data.ids[batch], dtype=torch.long)
    prefix = part.prefix(ids[:, :-1].contiguous())
    with torch.no_grad():
        stock = part.suffix(prefix)
    feats, valid = reader_inputs(store, None, data.win[batch], data.valid[batch].copy(),
                                 part.device, 'stitched')
    h = part.suffix(prefix, reader, feats, valid)
    targets = ids[:, 1:].contiguous().to(part.device)
    losses = token_losses(part, h, targets, a.chunk, targets.numel(), stock, a.anchor)
    norm = torch.nn.utils.clip_grad_norm_(reader.parameters(), 1., error_if_nonfinite=True).item()
    if not torch.isfinite(losses).all() or norm == 0:
        raise RuntimeError('nonfinite loss or dead reader gradient')
    optimizer.step()
    return dict(grad_norm=norm, nll=losses.mean().item())


def main():
    a = options()
    # Same 16 shuffled records per update and final 128 masked labels as A.
    a.exact_tokens, a.seed, a.rank, a.lr = 2000000, int(os.environ.get('PHASE2C_SEED', 71)), 128, .0005
    a.batch, a.accum, a.chunk, a.cache_batch, a.recompute = 16, 1, 128, 16, 4
    a.anchor, a.center, a.stage2, a.matched = .05, False, True, True
    a.qa_count, a.qa_batch, a.em_limit, a.eval_every = 512, 16, 128, 2500000
    if a.execute:
        a.out.mkdir(parents=True, exist_ok=True)
        a.guard = Budget(a.out, a.started, 0, a.limit_usd)
        a.guard()
        if (a.out/'complete.json').exists():
            print('Phase C already complete')
            return
    tr, screen, tables, q, d, qa = inputs(a)
    if not a.execute:
        print('CPU preflight only')
        return
    a.guard()
    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise RuntimeError('one dedicated CUDA BF16 device required')
    info = versions()
    settings(a, tr, info)
    print('Kernels', info, flush=True)
    sc = Sidecar(q, d)
    a.guard()
    part = EarlyPartition.load(a.qwen, 'full', ['cuda:0'], max(SITES), 'grouped_mm')
    part.recompute = a.recompute
    if list(part.cfg.ple_layer_ids) != [2] or part.text.layers[1].ple is None:
        raise ValueError('expected PLE only at zero-based block 1')
    # Fixed training windows only. Use three domains where available.
    first = {}
    for i, record in enumerate(tr.meta):
        first.setdefault(record['domain'], i)
    if len(first) != 3:
        raise ValueError('expected three training domains')
    windows = [torch.tensor(tr.ids[i:i+1, :-1], dtype=torch.long) for i in first.values()]
    with verified(part, windows, a.out, info, a.guard) as (report, refs):
        screen_sites(a, part, tables, tr, screen, sc, qa, report, refs)


if __name__ == '__main__':
    try:
        main()
    except StopRequested as err:
        print('Stopped', str(err), flush=True)
        raise SystemExit(75)
