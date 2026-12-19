"""A shared device-resident dictionary of packed L1 rows for both address maps."""
import copy
import numpy as np
import torch


def plan(layout, datasets, guard):
    """Build indices once. Each last axis holds 24 exact global addresses per arm."""
    needed = np.zeros(int(layout.mod.sum()), dtype=bool)
    views = []
    for data in datasets:
        view = copy.copy(data)
        view.win = np.empty((*data.win.shape[:-1], 2, 24), dtype=np.int32)
        for i in range(0, len(data), 128):
            guard()
            sl = slice(i, i+128)
            for perm in (0, 1):
                rows = layout.rows(data.win[sl], bool(perm))
                needed[rows] = True
                view.win[sl, ..., perm, :] = rows
        views.append(view)
    ids = np.flatnonzero(needed).astype(np.int32)
    if not len(ids):
        raise ValueError('no rows to gather')
    del needed
    # Use a transient 1.54 GB host inverse, never search the full table at fit time.
    inverse = np.empty(int(layout.mod.sum()), dtype=np.int32)
    inverse[ids] = np.arange(len(ids), dtype=np.int32)
    for view in views:
        for i in range(0, len(view), 128):
            guard()
            view.win[i:i+128] = inverse[view.win[i:i+128]]
    return ids, views


class Dense:
    def __init__(self, tables, ids, device, guard, block=262144):
        self.tables = tables
        (_, store), = tables.parts
        self.packed = torch.empty((len(ids), 264), dtype=torch.uint8, device=device)
        print('Dense rows', len(ids), 'packed bytes', self.packed.numel(), flush=True)
        # Each file region is traversed once, in order. Sequential reads avoid
        # cold random page faults even when the shard exceeds the host page cache.
        for array, dest in ((store.w, slice(0, 256)), (store.s, slice(256, 264))):
            for i in range(0, store.rows, block):
                guard()
                lo, hi = ids.searchsorted([i, i+block])
                if hi > lo:
                    chunk = np.array(array[i:i+block], copy=True)
                    raw = chunk[ids[lo:hi]-i]
                    self.packed[lo:hi, dest].copy_(torch.from_numpy(raw))
                if i % (128*block) == 0:
                    print('Packing', array.shape[1], i, store.rows, flush=True)
        self.projection = tables.wkv().to(device)
        self.product = tables.gate_product().to(device)

    def wkv(self):
        return self.projection

    def gate_product(self):
        return self.product

    def read(self, windows, permuted, device):
        if windows.shape[-1] == 4:
            # Only dynamic QA histories use the original alignment and store.
            return self.tables.read(windows, permuted, device)
        if windows.shape[-2:] != (2, 24):
            raise ValueError('invalid dense addresses')
        idx = torch.from_numpy(np.ascontiguousarray(windows[..., int(permuted), :])).to(device)
        raw = self.packed.index_select(0, idx.flatten())
        values = raw[:, :256].view(torch.float8_e4m3fn).float().reshape(-1, 8, 32)
        scales = raw[:, 256:].view(torch.float8_e8m0fnu).float()
        return (values * scales[..., None]).bfloat16().reshape(*idx.shape, 256)
