"""Phase E's only architecture change. The original Reader and trainer stay untouched."""
from contextlib import contextmanager

import torch
from torch.nn import functional as F

import experiment
from memory import Reader, rms


class Combined(Reader):
    def __init__(self, width, rank, wkv, qk):
        dim = qk.shape[-1]
        if wkv.shape != (5*dim, 6144) or qk.shape != (4, dim):
            raise ValueError('incompatible frozen donor projection and gates')
        # Build the exact 2D signed features and parameters, including RNG order.
        super().__init__(width, rank, qwen_only=True, control_dim=dim)
        self.qwen_only = False
        # Slicing output rows before the GEMM still uses every input head.
        projection = wkv.detach().view(5, dim, 6144)[:, ::5].contiguous()
        self.wkv = projection.flatten(0, 1)
        self.keep = dim - projection.shape[1]
        self.qk[:, self.keep:].copy_(qk.detach()[:, ::5])
        for name in ('selection', 'signs'):
            buf = getattr(self, name).view(5, dim)[:, :self.keep]
            setattr(self, name, buf.flatten().contiguous())

    def banks(self, h, features):
        q = (h.index_select(-1, self.selection).float()*self.signs).unflatten(-1, (5, self.keep))
        d = F.linear(features.flatten(-2).to(self.wkv.dtype), self.wkv).float().unflatten(-1, (5, -1))
        scale = q.square().mean(-1, keepdim=True).clamp_min(1e-12).sqrt()
        d = d * torch.rsqrt(d.square().mean(-1, keepdim=True).clamp_min(1e-12))
        return torch.cat((q, d*scale), dim=-1)

    def forward(self, h, features, valid, *, bypass=False):
        if bypass:
            return h
        streams = h.unflatten(-1, (4, self.width)).float()
        kv = self.banks(h, features)
        k, v = kv[..., :4, :], self.value(kv[..., 4, :])
        # Same weighted key numerator, denominator and residual gate as 2D.
        mapped = torch.stack([proj(torch.stack([k[..., s, :], k[..., s, :]*self.qk[s]]))
                              for s, proj in enumerate(self.keys)], dim=-2)
        normalized = mapped[1]*torch.rsqrt(mapped[0].square().mean(-1, keepdim=True)+1e-6)
        dot = (normalized*rms(streams)).sum(-1)/self.width**0.5
        gate = torch.sigmoid(dot.sign()*dot.abs().clamp_min(1e-6).sqrt()+self.bias)
        self.last_gate = (gate*valid[..., None]).detach()
        update = (self.alpha*gate).unsqueeze(-1)*v.unsqueeze(-2)
        return torch.where(valid[..., None], (streams+update).flatten(-2).to(h.dtype), h)


def make_combined(part, store, arm, rank, *, center, matched):
    if center or not matched or arm not in ('stitched', 'stitched-permuted'):
        raise ValueError('unexpected 2E reader configuration')
    reader = Combined(part.cfg.hidden_size, rank, store.wkv(), store.gate_product())
    return reader.to(part.device)


@contextmanager
def combined_factory():
    """Scope factory substitution to a single train/load in the single-process runner."""
    original = experiment.make_reader
    try:
        experiment.make_reader = make_combined
        yield
    finally:
        experiment.make_reader = original
