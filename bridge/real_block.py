"""VM only. One actual Qwen4 BF16 block, real donor and Stage 2 windows. Synthetic hidden input."""
import argparse
import os
from pathlib import Path
import torch
from address import Layout
from donors import Tables
from experiment import Data, inputs, make_reader
from qwen import Checkpoint, Partition, ROOT, Qwen4ExpForCausalLM, Qwen4ExpTextRotaryEmbedding

parser=argparse.ArgumentParser()
parser.add_argument('--site',type=int,choices=[15,31],default=31)
site=parser.parse_args().site
torch.set_num_threads(2)
torch.manual_seed(71)
cp=Checkpoint(os.path.join(os.environ.get('ENGRAM_BRIDGE_ROOT', '/data'), 'models/Qwen4-35B-A3B-BF16'))
cfg=cp.cfg
cfg._attn_implementation='eager'
cfg._experts_implementation='grouped_mm'
with torch.device('meta'):
    net=Qwen4ExpForCausalLM(cfg)
net.model.rotary_emb=Qwen4ExpTextRotaryEmbedding(cfg)
cp.bind(net.model.layers[site],ROOT+f'layers.{site}.','cpu')
p=Partition(net,site,shortcut=False)
# No vocabulary head is needed for this local derivative.
net.lm_head=torch.nn.Linear(1,1,bias=False).requires_grad_(False)
h=torch.randn((1,8,8192),dtype=torch.bfloat16)
with torch.no_grad():
    native=p._run(h,site,site+1)
    p=Partition(net,site)
    assert torch.equal(p._run(h,site,site+1),native)
print(f'PASS block {site} native vs short-context attention BF16',flush=True)
store=Tables(os.path.join(os.environ.get('ENGRAM_BRIDGE_ROOT', '/data'), 'engram/dsv41-1214'),'1')
ev=Data(Path(os.environ.get('ENGRAM_BRIDGE_ROOT', '/data')) / 'engram/data/phase2','eval')
for arm in ('real','permuted','qwen-only','stitched','stitched-permuted'):
    f,m=inputs(store,Layout(),ev.win[:1,:8].copy(),ev.valid[:1,:8].copy(),'cpu',arm)
    reader=make_reader(p,store,arm,128,matched=True)
    if reader.stitched:
        assert sum(v.numel() for v in reader.parameters())==14155784
    x=reader(h,f,m)
    if reader.stitched:
        assert torch.equal(x,h)
    y=p._run(x,site,site+1)
    y.float().square().mean().backward()
    if reader.stitched:
        assert reader.value.weight.grad.norm()>0 and reader.alpha.grad.norm()==0
        with torch.no_grad():
            reader.value.weight.add_(reader.value.weight.grad.sign(),alpha=-1e-5)
        reader.zero_grad(set_to_none=True)
        p._run(reader(h,f,m),site,site+1).float().square().mean().backward()
        assert all(k[0].weight.grad.norm()>0 for k in reader.keys)
    assert torch.isfinite(y).all() and 0<reader.alpha.grad.norm()<float('inf')
    assert all(par.grad is None for par in net.parameters())
    print(f'PASS real frozen block {site} input gradient',arm,reader.alpha.grad.norm().item(),flush=True)
    del reader,f,x,y
