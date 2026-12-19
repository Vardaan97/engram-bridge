"""CPU memory-mapped row store and the trainable residual reader."""
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

SHARD = 'model-00047-of-00048.safetensors'
PREFIX = 'layers.1.engram.'


class Store:
    def __init__(self, path, *, expected_rows=384006168, layer=1):
        self.prefix=f"layers.{layer}.engram."
        self.path = path = Path(path)
        if Path(str(path)+'.aria2').exists():
            raise RuntimeError(f'{path} still downloading')
        with path.open('rb') as f:
            n = int.from_bytes(f.read(8),'little')
            if not 0 < n <= 1000000:
                raise ValueError('unexpected shard header')
            self.header = json.loads(f.read(n))
        self.start = 8+n
        end = max(v['data_offsets'][1] for k,v in self.header.items() if k != '__metadata__')
        if end+self.start != path.stat().st_size:
            raise ValueError('truncated shard')
        self.rows = expected_rows
        self.w = self.array('embed.weight','F8_E4M3',(expected_rows,256))
        self.s = self.array('embed.scale','F8_E8M0',(expected_rows,8))

    def array(self, name, dtype, shape):
        meta = self.header[self.prefix+name]
        lo, hi = meta['data_offsets']
        if meta['dtype'] != dtype or tuple(meta['shape']) != shape or hi-lo != np.prod(shape):
            raise ValueError(f'Unexpected {name} shape or dtype')
        return np.memmap(self.path,mode='r',dtype=np.uint8,offset=self.start+lo,shape=shape)

    def gather(self, rows, device='cpu'):
        rows = np.asarray(rows, dtype=np.int64)
        unique, inverse = np.unique(rows.reshape(-1),return_inverse=True)
        if len(unique) == 0 or unique[0]<0 or unique[-1]>=self.rows:
            raise IndexError('donor rows outside table')
        # Advanced indexing copies only the requested bytes. Decode the packed unique rows.
        vals = torch.from_numpy(self.w[unique]).to(device).view(torch.float8_e4m3fn).float()
        scales = torch.from_numpy(self.s[unique]).to(device).view(torch.float8_e8m0fnu).float()
        values = (vals.reshape(-1,8,32)*scales[...,None]).flatten(1).bfloat16()
        return values.index_select(0,torch.from_numpy(inverse).to(device)).reshape(*rows.shape,256)

    def gate_product(self):
        weights=[]
        for name in ('q_weight','k_weight'):
            meta=self.header[self.prefix+name]
            lo,hi=meta['data_offsets']
            if meta['dtype']!='BF16' or meta['shape']!=[4,5120] or hi-lo!=40960:
                raise ValueError(f'invalid donor {name}')
            raw=np.memmap(self.path,mode='r',dtype='<u2',offset=self.start+lo,shape=(4,5120))
            weights.append(torch.from_numpy(raw.copy()).view(torch.bfloat16).float())
        return weights[0]*weights[1]

    def wkv(self):
        w = self.array('wkv.weight','F8_E4M3',(25600,6144))
        scales = torch.from_numpy(self.array('wkv.scale','F8_E8M0',(800,192)).copy()).view(torch.float8_e8m0fnu)
        # 32x32 scale tiles, unlike the embedding row's 1x32 groups.
        out = torch.empty((25600,6144),dtype=torch.bfloat16)
        for start in range(0,800,16):
            v = torch.from_numpy(w[start*32:(start+16)*32].copy()).view(torch.float8_e4m3fn)
            out[start*32:(start+16)*32].copy_((v.float().view(-1,32,192,32) *
                                               scales[start:start+16].float()[:,None,:,None]).flatten(2).flatten(0,1))
        if not torch.isfinite(out.float().norm()):
            raise ValueError('nonfinite wkv')
        return out


def rms(x):
    x = x.float()
    return x * torch.rsqrt(x.square().mean(-1,keepdim=True)+1e-12)


class Reader(nn.Module):
    def __init__(self, width=2048, rank=256, wkv=None, *, qwen_only=False, qk=None, center=None, control_dim=None):
        if qwen_only and wkv is not None:
            raise ValueError("Qwen-only cannot consume donor weights")
        super().__init__()
        self.width = width
        self.qwen_only = qwen_only
        self.stitched=wkv is not None or control_dim is not None
        if control_dim is not None and not qwen_only:
            raise ValueError('control requires Qwen-only features')
        if qwen_only:
            projected=5*control_dim if control_dim else 6144
            # Fixed sparse random projection of the CURRENT four-stream state.
            # One signed coordinate per output. No donor, IDs, history or table.
            g=torch.Generator().manual_seed(4011)
            idx=torch.cat([torch.randperm(4*width,generator=g) for _ in range((projected+4*width-1)//(4*width))])[:projected]
            self.register_buffer('selection',idx,persistent=False)
            self.register_buffer('signs',torch.randint(0,2,(projected,),generator=g).float()*2-1,persistent=False)
        self.register_buffer('wkv',wkv,persistent=False)
        if not self.stitched:
            self.project = nn.Sequential(nn.Linear(6144,rank,bias=False),nn.SiLU(),
                                         nn.Linear(rank,5*width,bias=False))
        else:
            if wkv is not None and (wkv.shape[0]%5 or wkv.shape[1]!=6144):
                raise ValueError('invalid stitched weight dimensions')
            dim=control_dim or wkv.shape[0]//5
            if qk is None:
                if dim==5120 and not qwen_only:
                    raise ValueError('real donor gate product required')
                qk=torch.ones(4,dim)
            if qk.shape!=(4,dim):
                raise ValueError('wrong donor gate shape')
            self.register_buffer('qk',qk,persistent=False)
            self.register_buffer('center',center,persistent=False)
            self.keys=nn.ModuleList([nn.Sequential(nn.Linear(dim,rank,bias=False),
                                      nn.Linear(rank,width,bias=False)) for _ in range(4)])
            self.value=nn.Linear(dim,width,bias=False)
            nn.init.zeros_(self.value.weight)
        self.bias = nn.Parameter(torch.full((4,),-2.0))
        self.alpha = nn.Parameter(torch.full((4,),0.5 if self.stitched else 0.025))

    def forward(self,h,features,valid,*,bypass=False):
        if bypass:
            return h
        streams = h.unflatten(-1,(4,self.width)).float()
        if self.qwen_only:
            features=h.index_select(-1,self.selection).float()*self.signs
        if not self.stitched:
            if self.qwen_only:
                features=features.unflatten(-1,(24,256))
            kv=self.project(rms(features).flatten(-2)).unflatten(-1,(5,self.width))
            k,v=kv[...,:4,:],kv[...,4,:]
            normalized=rms(k)
        else:
            if self.qwen_only:
                kv=features.unflatten(-1,(5,-1))
            else:
                # Donor wkv sees native raw rows, including their relative amplitudes.
                kv=F.linear(features.flatten(-2).to(self.wkv.dtype),self.wkv).float().unflatten(-1,(5,-1))
            if self.center is not None:
                kv=kv-self.center
            k,v=kv[...,:4,:],self.value(kv[...,4,:])
            # In donor space q*k weights the numerator only. Both weighted and
            # unweighted keys pass through the same stream-specific linear map.
            mapped=torch.stack([proj(torch.stack([k[...,s,:],k[...,s,:]*self.qk[s]]))
                                for s,proj in enumerate(self.keys)],dim=-2)
            normalized=mapped[1]*torch.rsqrt(mapped[0].square().mean(-1,keepdim=True)+1e-6)
        dot=(normalized*rms(streams)).sum(-1)/self.width**0.5
        gate = torch.sigmoid(dot.sign()*dot.abs().clamp_min(1e-6).sqrt()+self.bias)
        self.last_gate=(gate*valid[...,None]).detach()
        update = (self.alpha*gate).unsqueeze(-1)*v.unsqueeze(-2)
        return torch.where(valid[...,None],(streams+update).flatten(-2).to(h.dtype),h)
