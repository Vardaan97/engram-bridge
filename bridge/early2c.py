"""Keep the native pre-block hook, including the ID-dependent PLE at block 1."""
from dataclasses import dataclass

import torch
from torch.utils.checkpoint import checkpoint
from qwen import Partition


@dataclass
class BeforePLE:
    state: torch.Tensor
    ids: torch.Tensor

    def cpu(self):  # QA gold prefix cache
        return BeforePLE(self.state.cpu(), self.ids.cpu())


class SiteCache:
    def __init__(self, cache, data):
        self.cache = cache
        self.data = data

    def get(self, ii):
        state = self.cache.get(ii)
        if self.cache.site == 1:
            return BeforePLE(state, torch.tensor(self.data.ids[ii, :-1], dtype=torch.long))
        return state

    def stock(self, ii):
        return self.cache.stock(ii)


class EarlyPartition(Partition):
    # Load the full model at site 7. Prefix capture for all sites uses that
    # split. During fit/QA the site-1 suffix must additionally receive IDs.
    recompute = 4

    def prefix(self, ids):
        state = super().prefix(ids)
        return BeforePLE(state, ids) if self.site == 1 else state

    def suffix(self, h, reader=None, features=None, valid=None):
        ids = None
        if self.site == 1:
            if not isinstance(h, BeforePLE) or self.text.layers[1].ple is None:
                raise ValueError('site 1 requires input IDs and native PLE')
            ids = h.ids.to(self.device)
            h = h.state
        h = h.to(self.device)
        if reader is not None:
            h = reader(h, features, valid)
        end = len(self.text.layers)
        if self.recompute and torch.is_grad_enabled() and h.requires_grad:
            for start in range(self.site, end, self.recompute):
                # Bind segment boundaries now, including for later recomputation.
                def segment(x, lo=start, hi=min(start+self.recompute, end)):
                    return self._run(x, lo, hi, ids)
                h = checkpoint(segment, h, use_reentrant=True, preserve_rng_state=False)
        else:
            h = self._run(h, self.site, end, ids)
        return self.text.hyper_connection_mixer(h)
