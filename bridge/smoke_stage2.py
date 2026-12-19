"""Test incremental two-seed scheduling, controls, proxy math and QA without CUDA."""
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import numpy as np
import torch
from torch.nn import functional as F

from address import Layout
from donors import Tables, layers
from experiment import Cache, Data, compare_head, inputs, make_reader, qa_eval
from memory import Reader, rms
from qwen import Partition, tiny
from recipient import FLASH_NEXT, QWEN4
from smoke import smoke, Bytes, FixtureStore
from stage2 import run_schedule, schedule, qa_arm


def tests(root):
    smoke(root)
    part=Partition(tiny(),3)
    store=FixtureStore(root)
    assert QWEN4.cache_bytes(20000000)==327680000000 and FLASH_NEXT.residual_width==10240
    FLASH_NEXT.check(SimpleNamespace(hidden_size=2560,hc_count=4,num_hidden_layers=40,ple_layer_ids=[2]),31)
    assert layers('both')==(1,14) and [len(arms) for _,arms in schedule(71,193,'1')]==[5,3]
    # Reference rows from both hash layouts, tested without fetching shard 48.
    group=Tables.__new__(Tables)
    group.parts=[(Layout(i),store) for i in (1,14)]
    win=np.arange(24).reshape(1,6,4)
    for perm in (False,True):
        v=[rms(store.gather(layout.rows(win,perm),'cpu')) for layout,_ in group.parts]
        torch.testing.assert_close(group.read(win,perm,'cpu'),((v[0]+v[1])/2**.5).bfloat16())
        group.parts=group.parts[1:]
        assert torch.equal(group.read(win,perm,'cpu'),store.gather(Layout(14).rows(win,perm),'cpu'))
        group.parts.insert(0,(Layout(1),store))
    r=Reader(qwen_only=True)
    assert sum(p.numel() for p in r.parameters())==4194312
    h=torch.randn(1,3,8192)
    m=torch.ones(1,3,dtype=torch.bool)
    assert inputs(None,None,None,np.ones((1,3),bool),'cpu','qwen-only')[0] is None
    assert torch.equal(r(h,None,m),r(h,torch.randn(1,3,24,256),m))
    assert torch.equal(r(h,None,m)[:,0],r(h*torch.tensor([1,2,3]).view(1,3,1),None,m)[:,0])
    head=torch.nn.Linear(8,29)
    a,b=torch.randn(2,5,8),torch.randn(2,5,8)
    y=torch.randint(0,29,(2,5))
    ce,agree,kl=compare_head(head,a,b,y,3)
    logp=F.log_softmax(head(b),-1)
    ref=F.log_softmax(head(a),-1)
    expected=F.kl_div(ref,logp,log_target=True,reduction='none').sum(-1).mean(-1)
    torch.testing.assert_close(torch.tensor(kl),expected)
    torch.testing.assert_close(torch.tensor(agree),(ref.argmax(-1)==logp.argmax(-1)).float().mean(-1))
    assert compare_head(head,a,a,y,4)[1:]==[[1.0,1.0],[0.0,0.0]]
    print('PASS fixed-feature control, layer 14/both mock, recipient shapes, exact agreement and KL direction')
    tr,ev=Data(root,'train'),Data(root,'eval')
    ev.meta[0]['domain']='external_code'
    caches=[]
    for data in (tr,ev):
        c=Cache(root/'cache2',data,'smoke2')
        c.build(part,data,2)
        caches.append(c.open())
    out=root/'two-seeds'
    opts=SimpleNamespace(out=out,seed=71,second_seed=193,donor_layer='1',rank=16,lr=0.002,batch=2,accum=1,
                         chunk=8,signature='tiny2',fingerprint=tr.fingerprint,qa_count=2,qa_batch=2)
    qa=[dict(id='x',source='squad',title='toy',question='2+2?',answers=['4']),
        dict(id='y',source='nq_open',title='',question='what is twelve times four?',answers=['48'])]
    run_schedule(opts,part,store,tr,ev,caches,Bytes(),qa)
    for seed,arms in schedule(71,193,'1'):
        folder=out/f'seed-{seed}'
        assert len(list(folder.glob('*.done.json')))==len(arms)+1
        result=json.loads((folder/'nll.json').read_text())
        assert set(result['out_of_source']['arms'])==set(arms+['bypass'])
        assert result['in_source']['arms']['bypass']['kl_bridged_to_stock']==0
        assert result['all']['arms']['real']['stock_top1_retained']==result['all']['arms']['real']['top1_agreement']
        assert 'real minus permuted' in result['all']['paired']
        if seed==71:
            assert 'stitched minus stitched-permuted' in result['all']['paired']
        assert set(json.loads((folder/'qa.json').read_text()))=={'all','nq_open','squad'}
    assert 'stitched' not in json.loads((out/'two-seed-nll.json').read_text())['all']['arms']
    before=(out/'seed-71/real.pt').stat().st_mtime_ns
    run_schedule(opts,part,store,tr,ev,caches,Bytes(),qa)
    assert before==(out/'seed-71/real.pt').stat().st_mtime_ns
    # Right-padding must leave each prompt's results unchanged.
    other=root/'serial'
    other.mkdir()
    qa_arm(part,None,Bytes(),qa,'bypass',None,other,2,batch=1)
    serial=json.loads((other/'qa-records.json').read_text())
    batched=json.loads((out/'seed-71/qa-records.json').read_text())
    for a,b in zip(serial,batched):
        u,v=a['arms']['bypass'],b['arms']['bypass']
        assert u['prediction']==v['prediction'] and abs(u['gold_logp']-v['gold_logp'])<1e-4
    print('PASS eight fits, incremental NLL/QA, paired bootstrap, batched generation vs serial and resume')


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as root:
        tests(Path(root))
