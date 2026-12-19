"""Offline CPU smoke suite using actual Transformers Qwen4 blocks and a tiny synthetic table."""
import json
import tempfile
from unittest.mock import patch
from qwen import Checkpoint, ROOT, PLE
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from safetensors.torch import save_file
from address import Layout
from memory import Reader, Store, PREFIX, rms
from qwen import tiny, Partition
from experiment import (Cache, Data, train, evaluate, loaded, qa_eval, atomic_json,
                        sha, token_losses, summarize)


class FixtureStore:
    def __init__(self,root):
        path=root/'synthetic.safetensors'
        raw=torch.randn(1031,256).to(torch.float8_e4m3fn)
        s=torch.randint(-4,3,(1031,8)).float().exp2().to(torch.float8_e8m0fnu)
        save_file({PREFIX+'embed.weight':raw,PREFIX+'embed.scale':s},path)
        self.store=Store(path,expected_rows=1031)
        ids=np.array([[5,22,5],[1030,0,1]])
        expected=(raw.float().reshape(-1,8,32)*s.float()[...,None]).reshape(-1,256).bfloat16()
        assert torch.equal(self.store.gather(ids),expected[ids])
        for invalid in (-1,1031):
            try:
                self.store.gather([invalid])
            except IndexError:
                pass
            else:
                raise AssertionError('out of bounds read')
        self.matrix=torch.randn(80,6144)/80

    def gather(self,rows,device):
        return self.store.gather(rows%1031,device)

    def wkv(self):
        return self.matrix


class Bytes:
    """Deliberately small vocabulary for synthetic QA only."""
    def __init__(self):
        self.q=self

    def get_vocab_size(self):
        return 512

    def ids(self,s):
        return list(s.encode())

    def decode(self,x):
        return bytes(i%256 for i in x).decode(errors='replace')

    def align(self,x):
        w=np.full((len(x),4),2,dtype=np.int32)
        for i in range(len(x)):
            seq=x[:i+1][-4:][::-1]
            w[i,:len(seq)]=seq
        return w,np.ones(len(x),dtype=bool)


def loader_probe(m,x,native,root):
    # Round-trip actual model tensors under HF names, including split native PLE.
    root.mkdir()
    table={}
    for k,v in m.state_dict().items():
        name=ROOT+k[len('model.'):] if k.startswith('model.') else k
        if name.endswith(PLE):
            name=name.removesuffix('.weight')+'.shard_0.weight'
        table[name]=v.contiguous()
    save_file(table,root/'tiny.safetensors')
    atomic_json(root/'model.safetensors.index.json',{'weight_map':{k:'tiny.safetensors' for k in table}})
    atomic_json(root/'config.json',{'text_config':m.config.to_dict()})
    cp=Checkpoint(root)
    cp.fixture=True
    with patch('qwen.Checkpoint',return_value=cp):
        left=Partition.load(root,'prefix',['cpu'],site=3,experts='eager')
        right=Partition.load(root,'suffix',['cpu'],site=3,experts='eager')
        full=Partition.load(root,'full',['cpu','cpu'],site=3,experts='eager')
        assert right.text.embed_tokens.weight.is_meta and left.model.lm_head.weight.is_meta
        got=right.model.lm_head(right.suffix(left.prefix(x)))
        assert torch.equal(got,full.logits(x))
        assert torch.equal(got,native)
    print('PASS lazy checkpoint loader and prefix/suffix partition round trip')


def smoke(root):
    torch.set_num_threads(1)
    m=tiny()
    x=torch.randint(0,500,(2,16))
    native=m(x,use_cache=False).logits
    loader_probe(m,x,native,root/"checkpoint")
    part=Partition(m,3)
    store=FixtureStore(root)
    assert sum(p.numel() for p in Reader().parameters())==4194312
    reader=Reader(32,16)
    with part.hook(reader,bypass=True):
        assert torch.equal(native,m(x,use_cache=False).logits)
    h=part.prefix(x)
    assert not h.requires_grad and h.shape==(2,16,128)
    assert torch.equal(native,part.logits(x))
    w=np.arange(2*16*4).reshape(2,16,4)
    real=store.gather(Layout().rows(w),'cpu')
    perm=store.gather(Layout().rows(w,True),'cpu')
    assert not torch.equal(real,perm)
    torch.testing.assert_close(rms(real).square().mean(-1),rms(perm).square().mean(-1))
    valid=torch.ones(2,16,dtype=torch.bool)
    valid[:,1]=False
    assert torch.equal(reader(h,real,valid)[:,1],h[:,1])
    with part.hook(reader,real,valid):
        hook=m(x,use_cache=False).logits
    routed=part.logits(x,reader,real,valid)
    assert torch.equal(hook,routed) and not torch.equal(hook,native)
    print('PASS native/bypass/split logits, four streams, permutation, masks, hook and 4,194,312 parameters')
    u=part.suffix(h,reader,real,valid)
    loss=torch.nn.functional.cross_entropy(part.model.lm_head(u).flatten(0,1),x.flatten())
    grad=torch.autograd.grad(loss,u,retain_graph=True)[0]
    u.retain_grad()
    token_losses(part,u,x,5,x.numel())
    torch.testing.assert_close(u.grad,grad)
    assert all(p.grad is None for p in m.parameters())
    print('PASS chunked CE gradient and frozen backbone')
    rng=np.random.default_rng(91)
    for split in ('train','eval'):
        ids=rng.integers(0,500,size=(4,17),dtype=np.int32)
        np.save(root/f'{split}.ids.npy',ids)
        np.save(root/f'{split}.win.npy',rng.integers(0,99092,size=(4,16,4),dtype=np.int32))
        np.save(root/f'{split}.valid.npy',np.ones((4,16),dtype=bool))
        atomic_json(root/f'{split}.json',[dict(domain='test',doc=str(i//2)) for i in range(4)])
    atomic_json(root/'manifest.json',dict(files={p.name:sha(p) for p in root.glob('*.npy')}))
    trainset,ev=Data(root,'train'),Data(root,'eval')
    opts=SimpleNamespace(seed=71,rank=16,lr=0.002,batch=2,accum=1,chunk=8,
                         signature='tiny',fingerprint=trainset.fingerprint)
    for dtype in (torch.float32,torch.bfloat16):
        class Cast:
            def prefix(self,x):
                return part.prefix(x).to(dtype)
        for data in (trainset,ev):
            cache=Cache(root/str(dtype),data,'tiny')
            cache.build(Cast(),data,2)
            cache.open()
            idx=np.array([0,1])
            assert torch.equal(cache.get(idx),Cast().prefix(torch.tensor(data.ids[idx,:-1])))
    tr=Cache(root/str(torch.float32),trainset,'tiny').open()
    va=Cache(root/str(torch.float32),ev,'tiny').open()
    readers={'bypass':None}
    for arm in ['real','permuted','stitched','stitched-permuted']:
        fitted=train(part,store,trainset,tr,arm,root,opts)
        assert not torch.equal(fitted.alpha.detach(),torch.full((4,),0.025))
        readers[arm]=loaded(part,store,arm,root,opts)
        for p,q in zip(fitted.parameters(),readers[arm].parameters()):
            assert torch.equal(p,q)
    summary=evaluate(part,store,ev,va,readers,root,opts)
    assert summary['all']['documents']==2
    for arm in ['real','permuted']:
        ii=np.array([0,1])
        x=torch.tensor(ev.ids[ii,:-1])
        f=store.gather(Layout().rows(ev.win[ii],arm=='permuted'),'cpu')
        mask=torch.tensor(ev.valid[ii])
        assert torch.equal(part.suffix(va.get(ii),readers[arm],f,mask),
                           part.suffix(part.prefix(x),readers[arm],f,mask))
    qa_eval(part,store,Bytes(),[dict(id='x',title='toy',question='2+2?',answers=['4'])],
            readers,root,1,max_new=2)
    assert all(p.grad is None for p in m.parameters())
    print('PASS caches FP32/BF16, real/permuted/stitched controls, checkpoints, paired NLL, greedy QA and logp')


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        smoke(Path(tmp))
