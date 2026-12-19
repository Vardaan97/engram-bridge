"""CPU-only full two-phase miniature including stock cache, ridge, PLE control and QA."""
from pathlib import Path
from types import SimpleNamespace
import json
import tempfile
import time
import numpy as np
import torch
from torch.nn import functional as F

from address import Layout
from donors import Tables
from experiment import token_losses,atomic_json,Data,sha
from memory import Reader
from phase_cache import screen_split
from phase_eval import head_metrics
from phases import run,Budget,StopRequested
from probe import ridge
from qwen import tiny,Partition
from smoke import FixtureStore,Bytes


def main(root):
    torch.set_num_threads(2)
    torch.manual_seed(31)
    part=Partition(tiny().bfloat16(),5)
    # KL direction and chunked gradient independent of implementation.
    shape=(2,5,32)
    a=torch.randn(shape,dtype=torch.bfloat16)
    b=torch.randn_like(a).requires_grad_()
    y=torch.randint(0,500,(2,5))
    ref=part.model.lm_head(a).float().log_softmax(-1)
    lp=part.model.lm_head(b).float().log_softmax(-1)
    objective=F.nll_loss(lp.flatten(0,1),y.flatten())+.05*(lp.exp()*(lp-ref)).sum(-1).mean()
    expected=torch.autograd.grad(objective,b)[0]
    token_losses(part,b,y,3,10,a,.05)
    torch.testing.assert_close(b.grad,expected,rtol=.02,atol=.0001)
    diag=head_metrics(part.model.lm_head,a,b,y,3)
    torch.testing.assert_close(diag[...,4],torch.minimum(lp.exp(),ref.exp()).sum(-1))
    x=torch.randn(100,8)
    assert ridge(x.clone(),{1:x@torch.randn(8,4)},80)['1']>.99
    print('PASS ridge, KL-anchored chunked gradient and 1-TV',flush=True)
    rng=np.random.default_rng(91)
    for split,n in [('train',8),('eval',16)]:
        ids=rng.integers(0,500,size=(n,17),dtype=np.int32)
        np.save(root/f'{split}.ids.npy',ids)
        np.save(root/f'{split}.win.npy',rng.integers(0,99092,size=(n,16,4),dtype=np.int32))
        np.save(root/f'{split}.valid.npy',np.ones((n,16),dtype=bool))
        atomic_json(root/f'{split}.json',[dict(domain='en' if i%2 else 'external_en',doc=split+str(i)) for i in range(n)])
    atomic_json(root/'manifest.json',dict(files={p.name:sha(p) for p in root.glob('*.npy')}))
    tr,ev=Data(root,'train'),Data(root,'eval')
    screen,confirm=screen_split(ev,cap=4)
    assert not {r['doc'] for r in screen.meta}&{r['doc'] for r in confirm.meta}
    fixture=FixtureStore(root)
    stores={}
    for layer in (1,14):
        store=Tables.__new__(Tables)
        store.parts=[(Layout(layer),fixture)]
        store.gate_product=lambda: torch.arange(64).reshape(4,16).float()/32
        stores[layer]=store
    qa=[dict(id='x',source='squad',title='toy',question='2+2?',answers=['4']),
        dict(id='y',source='nq_open',title='',question='where is X?',answers=['48'])]
    for phase in ('A','B'):
        out=root/phase
        out.mkdir()
        opts=SimpleNamespace(phase=phase,out=out,cache_dir=out/'cache',batch=2,accum=1,seed=71,
            second_seed=193,signature=dict(test=phase),rank=4,lr=.0005,anchor=.05,center=False,
            stage2=True,matched=True,exact_tokens=124,chunk=16,qa_count=2,qa_batch=2,em_limit=1,
            guard=Budget(out,time.time(),0,5),taps=(3,5,7),grid=[(1,5),(14,3),(1,3)],site=3,
            donor_layer=1,eval_every=64,probe_args=dict(sites=(1,3,5),limits=(4,4)))
        run(opts,part,stores,tr,screen,confirm,Bytes(),qa)
        assert (out/'complete.json').exists()
        assert part.text.layers[1].ple is not None
        folder=out/('without-ple' if phase=='A' else 'seed-71')
        if phase=='A':
            assert len(json.loads((out/'probe.json').read_text())['scores'])==4
            assert len(json.loads((out/'pairs.json').read_text()))==3
        else:
            assert (out/'two-seed-nll.json').exists() and (folder/'address-swap-nll.npy').exists()
            assert (folder/'at-64'/'nll.json').exists()
        d=json.loads((folder/'nll.json').read_text())
        assert set(d['all']['arms']['stitched']['drift'])=={'3','5','7'}
        assert d['all']['arms']['bypass']['one_minus_tv']==1
        q=json.loads((folder/'qa.json').read_text())
        assert q['all']['em_n']==1 and q['all']['gold_logp_n']==2
        check=torch.load(folder/'stitched.pt',map_location='cpu',weights_only=True)['reader']
        assert not torch.equal(check['alpha'],torch.full((4,),.5))
        assert not torch.equal(check['bias'],torch.full((4,),-2.))
        print('PASS phase',phase,'gate movement',check['alpha'].tolist(),check['bias'].tolist(),flush=True)
    (out/'STOP').touch()
    try:
        opts.guard()
    except StopRequested:
        pass
    else:
        raise AssertionError('STOP ignored')
    print('PASS selection, held-out confirmation, PLE restoration, eight screen fits, five confirmation fits, STOP')


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as temp:
        main(Path(temp))
