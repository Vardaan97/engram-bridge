"""Read-only, digest-pinned import of one 2D checkpoint and secondary records."""
import math
from pathlib import Path
import sys
import torch
import numpy as np

from experiment import sha
from phase2d import read, PREREG, CONTROL, REAL, SEEDS, PARAMETERS, ROWS

HERE = Path(__file__).resolve().parent
RECEIPT = HERE/'checks/phase2e-inputs.sha256'
DIGEST = 'e64ddafc47ad254f84085a1713b89005cd32c727b30371294a62b569ea7184aa'
FIELDS = ('exact_tokens', 'rank', 'lr', 'batch', 'accum', 'chunk', 'anchor', 'center',
          'matched', 'qa_count', 'qa_batch', 'em_limit', 'recompute', 'cache_batch')
METRICS = ('em', 'gold_logp', 'gold_logp_per_token')


def check_qa(rows, qa, arm):
    def identity(r):
        return (r['id'], r['source'], r['topic'])
    if [identity(r) for r in rows] != [(q['id'], q.get('source', 'squad'), q['title']) for q in qa]:
        raise ValueError('QA identity or order changed')
    for r in rows:
        scores = r['arms'][arm]
        if scores['em'] not in (0, 1) or not all(math.isfinite(scores[m]) for m in METRICS):
            raise ValueError('invalid QA records')


def verify(root, splits, qa):
    if sha(RECEIPT) != DIGEST or sha(HERE/'PREREG-2D.md') != PREREG:
        raise ValueError('changed 2D inputs receipt or preregistration')
    for row in RECEIPT.read_text().splitlines():
        digest, name = row.split()
        if sha(root/name) != digest:
            raise ValueError('wrong prior file '+name)
    final = root/'final/phaseD'
    spec = read(final/'spec.json')
    tr, _, confirm = splits
    if (spec['phase'], spec['prereg'], spec['data'], spec['parameters'], spec['rows']) != (
            'D', PREREG, tr.fingerprint, PARAMETERS, ROWS):
        raise ValueError('wrong 2D experiment')
    for name, digest in spec['code'].items():
        if sha(HERE/name) != digest:
            raise ValueError('changed original 2D code '+name)
    path = root/'ckpt/phaseD/seed-311/qwen-only.pt'
    saved = torch.load(path, map_location='cpu', weights_only=True)
    expected = dict(arm=CONTROL, seed=311, rank=128, lr=.0005, batch=16, accum=1,
                    records=len(tr), data=tr.fingerprint, model=spec)
    if saved['signature'] != expected or saved['step'] != 1465:
        raise ValueError('incorrect or unfinished 2D control')
    if sum(x.numel() for x in saved['reader'].values()) != PARAMETERS:
        raise ValueError('wrong 2D control capacity')
    del saved
    for seed in SEEDS:
        folder = final/f'seed-{seed}'
        loss = read(folder/'losses.json')
        rows = read(folder/'qa-records.json')
        if loss['metadata'] != confirm.meta:
            raise ValueError('2D confirmation order differs')
        for arm in ([REAL, CONTROL] if seed == 311 else [REAL]):
            values = np.asarray(loss['losses'][arm])
            if values.shape != (len(confirm),) or not np.isfinite(values).all():
                raise ValueError('bad 2D losses')
            check_qa(rows, qa, arm)
    print('Verified 2D code, checkpoint step 1465, spec, confirmation metadata and QA', flush=True)
    return spec


if __name__ == '__main__':
    from audit2d import corpus
    from memory import Reader
    data, prior = map(Path, sys.argv[1:])
    splits, qa = corpus(data)
    verify(prior, splits, qa)
    reader = Reader(2048, 128, qwen_only=True, control_dim=5120)
    ckpt = torch.load(prior/'ckpt/phaseD/seed-311/qwen-only.pt', map_location='cpu', weights_only=True)
    reader.load_state_dict(ckpt['reader'])
    assert all(torch.isfinite(p).all() for p in reader.parameters())
    print('PASS strict CPU load of original Qwen-only 311, all weights finite')
