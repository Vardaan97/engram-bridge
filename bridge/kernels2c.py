"""Explicit single-process Qwen4Exp dispatch. No automatic fallback during a run."""
from contextlib import contextmanager
from importlib.metadata import version
import inspect
import math

import torch
from transformers.models.qwen4_exp import modeling_qwen4_exp as model
from experiment import atomic_json

PIN = '0.6.2'
LIMITS = dict(rms=0.40, relative_rms=0.20, worst_token_rms=1.5, mean_kl=0.03, disagreement=0.10)  # operator 18 Dec: full-model BF16+MoE drift; layer parity cos 0.99997; see parity-run1.json
LAYER_LIMITS = dict(max_rel_l2=0.02, min_cos=0.999)
SUFFIX_LIMITS = dict(min_cos=0.75, min_norm_ratio=0.7, max_norm_ratio=1.5)  # operator 18 Dec: run3 cos 0.829 ratio 1.348 over 39 MoE blocks; single-layer dx cos 0.99996; all arms share kernels; 2B confirm on reference kernels
NAMES = ('torch_chunk_gated_delta_rule', 'causal_conv1d_fn')


def versions():
    packages = {p: version(p) for p in ('flash-linear-attention', 'fla-core', 'triton', 'transformers', 'torch', 'numpy')}
    if any(packages[p] != PIN for p in ('flash-linear-attention', 'fla-core')):
        raise RuntimeError('wrong FLA version')
    if torch.__version__.split('+')[0] != '2.14.0' or torch.version.cuda != '13.0':
        raise RuntimeError('use the approved Torch 2.14.0 / CUDA 13.0 image')
    return dict(packages=packages, cuda=torch.version.cuda, device=torch.cuda.get_device_name(0),
                delta='fla.ops.gated_delta_rule.chunk_gated_delta_rule',
                conv='fla.modules.causal_conv1d.causal_conv1d/triton')


def fast_functions():
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule
    from fla.modules.causal_conv1d import causal_conv1d

    def conv(x, weight, bias=None, activation=None, **kwargs):
        if kwargs:
            raise ValueError(f'unexpected conv arguments {list(kwargs)}')
        y, _ = causal_conv1d(x.transpose(1, 2).contiguous(), weight, bias,
                             activation=activation, backend='triton')
        return y.transpose(1, 2)

    return chunk_gated_delta_rule, conv


def reference_functions():
    refs = tuple(inspect.unwrap(getattr(model, name)) for name in NAMES)
    if any(f.__module__ != model.__name__ or f.__name__ != n for f, n in zip(refs, NAMES)):
        raise RuntimeError('could not isolate Transformers reference kernels')
    return refs


@contextmanager
def dispatch(functions):
    saved = [getattr(model, n) for n in NAMES]
    calls = dict.fromkeys(NAMES, 0)

    def counted(name, fn):
        def call(*args, **kwargs):
            calls[name] += 1
            return fn(*args, **kwargs)
        return call

    try:
        for n, f in zip(NAMES, functions, strict=True):
            setattr(model, n, counted(n, f))
        yield calls
    finally:
        for n, f in zip(NAMES, saved):
            setattr(model, n, f)


def compare(ref, actual):
    ref, actual = ref.float(), actual.float()
    diff = actual - ref
    rms = diff.square().mean().sqrt()
    lp, other = ref.log_softmax(-1), actual.log_softmax(-1)
    return dict(rms=rms.item(), relative_rms=(rms/ref.square().mean().sqrt().clamp_min(1e-9)).item(),
                worst_token_rms=diff.square().mean(-1).max().sqrt().item(),
                mean_kl=(lp.exp()*(lp-other)).sum(-1).mean().item(),
                disagreement=(ref.argmax(-1) != actual.argmax(-1)).float().mean().item(),
                max_abs=diff.abs().max().item())


def vector_metrics(ref, actual):
    if ref is None or actual is None or ref.shape != actual.shape:
        raise RuntimeError('missing or mismatched parity tensor')
    ref, actual = (x.detach().double().flatten() for x in (ref, actual))
    nr, na = ref.norm(), actual.norm()
    if not (nr > 0 and na > 0 and nr.isfinite() and na.isfinite()):
        raise RuntimeError('zero or nonfinite parity tensor')
    metrics = dict(rel_l2=((actual-ref).norm()/nr).item(),
                   cos=(torch.dot(ref, actual)/(nr*na)).clamp(-1, 1).item(), norm_ratio=(na/nr).item())
    if not all(map(math.isfinite, metrics.values())):
        raise RuntimeError('nonfinite parity metrics')
    return metrics


def layer_parity(part, refs, fast, length):
    # Identical BF16 inputs and upstream derivatives, independent of model RNG.
    generator = torch.Generator(device=part.device).manual_seed(71)
    shape = (2, length, part.cfg.hidden_size)
    x, dy = [torch.randn(shape, dtype=torch.bfloat16, device=part.device,
                         generator=generator) for _ in range(2)]

    def run(functions):
        leaf = x.clone().requires_grad_()
        with dispatch(functions) as calls:
            y = part.text.layers[1].linear_attn(leaf, cache=None, attention_mask=None)
            y.backward(dy)
        if any(calls[n] != 1 for n in NAMES):
            raise RuntimeError(f'linear_attn dispatch failed at T={length}: {calls}')
        return y.detach(), leaf.grad

    y, dx = run(refs)
    fast_y, fast_dx = run(fast)
    return dict(batch=2, length=length, y=vector_metrics(y, fast_y),
                dx=vector_metrics(dx, fast_dx))


@contextmanager
def verified(part, windows, out, info, guard, fast=None):
    """Run reference in isolation, then keep fast functions bound until all arms finish."""
    report = dict(environment=info, limits=LIMITS, layer_limits=LAYER_LIMITS,
                  suffix_limits=SUFFIX_LIMITS, linear_attn=[], windows=[], passed=False)
    path = out/'parity.json'
    atomic_json(path, report)
    refs = reference_functions()
    fast = fast or fast_functions()
    for length in (256, 37):
        guard()
        metrics = layer_parity(part, refs, fast, length)
        report['linear_attn'].append(metrics)
        print('Block 1 linear_attn parity', metrics, flush=True)
        atomic_json(path, report)
        for name in ('y', 'dx'):
            m = metrics[name]
            if m['rel_l2'] > LAYER_LIMITS['max_rel_l2'] or m['cos'] < LAYER_LIMITS['min_cos']:
                raise RuntimeError(f'linear_attn {name} parity failed at T={length}: {m}')
    # Reference and alternative use the same frozen weights and full vocab.
    with torch.no_grad(), dispatch(refs) as counts:
        reference = []
        for ids in windows:
            guard()
            reference.append(part.logits(ids).cpu())
        report['reference_calls'] = counts
    with dispatch(fast) as calls:
        with torch.no_grad():
            for ref, ids in zip(reference, windows, strict=True):
                guard()
                metrics = compare(ref.to(part.device), part.logits(ids))
                if not all(map(math.isfinite, metrics.values())):
                    raise RuntimeError('nonfinite parity logits')
                report['windows'].append(metrics)
                print('Parity', metrics, flush=True)
                atomic_json(path, report)
            report['fast_calls'] = calls.copy()
            expected = len(windows)*sum(hasattr(block, 'linear_attn') for block in part.text.layers)
            report['logits_passed'] = (
                expected > 0 and all(counts[n] == calls[n] == expected for n in NAMES)
                and all(m[k] <= v for m in report['windows'] for k, v in LIMITS.items())
            )
            atomic_json(path, report)
            if not report['logits_passed']:
                raise RuntimeError('kernel dispatch or logit parity failed, see parity.json')
        del reference, ref
        # The caller publishes passed=True only after suffix parity and the dense step.
        yield report, refs
