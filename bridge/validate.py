"""Reference checks, CPU only. Does not import DeepSeek's GPU kernel module."""
import argparse
import ast
import importlib.util
import json
import os
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
import torch
from safetensors import safe_open

from address import Sidecar, Layout
from memory import Store, PREFIX, SHARD


def reference(root, stem):
    p=root/'inference'/f'{stem}.py'
    return p if p.exists() else root/f'inference_{stem}.py'


def check_address(root,qfile):
    sc = Sidecar(qfile, root/'tokenizer.json')
    spec = importlib.util.spec_from_file_location('official_engram',reference(root,'engram'))
    ref = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = ref
    spec.loader.exec_module(ref)
    cfg = SimpleNamespace(**json.loads((root/'config.json').read_text())['text_config'])
    cfg.engram_pad_id, cfg.max_batch_size, cfg.max_seq_len = 2, 1, 512
    class Wrapper:
        backend_tokenizer = sc.d
        def __len__(self):
            return self.backend_tokenizer.get_vocab_size()
    layout=ref.EngramLayout.from_args(cfg)
    state=ref.NgramHashState(cfg,layout,Wrapper())
    np.testing.assert_array_equal(sc.map,state.token_map.numpy())
    cases=['The capital of France is','ये हिन्दी में 12345.01', '👩🏽‍🔬 café e\u0301  中文\n',
           'def foo(a: int):\n    return 12*a  # 123456', '\t The THE thé  ', '生命科学 2026']
    checked=0
    for text in cases:
        ids=sc.ids(text)
        w,valid=sc.align(ids)
        prefix=b''
        for t,token in enumerate(ids):
            prefix+=sc.piece(token)
            if not valid[t]:
                continue
            raw=sc.d.encode(prefix.decode(),add_special_tokens=False).ids
            expected=state(torch.tensor([raw]),0)[0,-1].numpy()
            for j,layer in enumerate((1,14)):
                np.testing.assert_array_equal(Layout(layer).rows(w[t]),expected[j])
            checked+=1
        extended=sc.align(ids+[0,1,2])
        np.testing.assert_array_equal(w,extended[0][:len(ids)])
        np.testing.assert_array_equal(valid,extended[1][:len(ids)])
    w,m=sc.align([0,248044,1])
    assert not m[1] and np.array_equal(w[2],sc.align([1])[0][0])
    w,m=sc.align(sc.ids(cases[0]))
    assert Layout().rows(w[-1])[0] == 8434518 and Layout(14).rows(w[-1])[0] == 15511642
    for layer in (1,14):
        lay=Layout(layer)
        assert lay.mod.sum() == (384006168 if layer==1 else 384016682)
        original,ctrl=lay.rows(w),lay.rows(w,True)
        assert (ctrl>=lay.offset).all() and (ctrl<lay.offset+lay.mod).all()
        assert (original!=ctrl).all()
    print(f'PASS full compressed map, {checked} valid prefixes × 48 hashes, resets and causal extension')


def check_store(root, count=2048):
    path=root/SHARD
    store=Store(path)
    # Execute the exact released forward body in isolation. Avoid importing the full
    # inference model, which imports CUDA-only kernels and initializes distributed state.
    tree=ast.parse(reference(root,'model').read_text())
    cls=next(x for x in tree.body if isinstance(x,ast.ClassDef) and x.name=='ParallelEngramEmbedding')
    f=next(x for x in cls.body if isinstance(x,ast.FunctionDef) and x.name=='forward')
    f.decorator_list=[]
    ns=dict(torch=torch,F=torch.nn.functional,world_size=1)
    exec(compile(ast.Module([f],type_ignores=[]),'reference_forward','exec'),ns)
    rng=np.random.default_rng(718)
    idx=np.r_[0,store.rows-1,rng.choice(store.rows-2,size=count,replace=False)+1,0,0]
    # PyTorch's CPU embedding kernel may not implement float8, so gather via a
    # uint8 view and feed the unchanged bit patterns to the source dequantizer.
    class Embedding:
        @staticmethod
        def embedding(ids,table):
            return torch.nn.functional.embedding(ids,table.view(torch.uint8)).view(table.dtype)
    with safe_open(str(path),framework='pt',device='cpu') as f:
        ref=SimpleNamespace(vocab_start_idx=0,vocab_end_idx=store.rows,block_size=32,
            weight=f.get_tensor(PREFIX+'embed.weight'),scale=f.get_tensor(PREFIX+'embed.scale'))
        try:
            expected=ns['forward'](ref,torch.from_numpy(idx))
            source='native embedding'
        except (RuntimeError,NotImplementedError) as e:
            if 'float8' not in str(e).lower():
                raise
            ns['F']=Embedding
            expected=ns['forward'](ref,torch.from_numpy(idx))
            source='uint8 embedding fallback'
    actual=store.gather(idx.reshape(2,-1)).reshape(-1,256)
    torch.testing.assert_close(actual,expected,rtol=0,atol=0)
    assert torch.isfinite(actual).all() and (actual.abs().sum(-1)>0).float().mean() > 0.99
    print(f'PASS {len(set(idx))} unique rows, {source}, BF16 exact, RMS={actual.float().square().mean().sqrt().item():.7g}')
    matrix=store.wkv()
    assert matrix.shape==(25600,6144) and matrix.abs().max()>0
    print('PASS block-scaled wkv finite',tuple(matrix.shape))


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--donor',type=Path,default=Path(os.environ.get('ENGRAM_BRIDGE_ROOT', '/data')) / 'engram/dsv41-1214')
    ap.add_argument('--q',type=Path,default=Path(os.environ.get('ENGRAM_BRIDGE_ROOT', '/data')) / 'models/Qwen4-35B-A3B-FP8/tokenizer-compat/tokenizer.json')
    ap.add_argument('--rows',action='store_true')
    args=ap.parse_args()
    torch.set_num_threads(2)
    check_address(args.donor,args.q)
    if args.rows:
        check_store(args.donor)
