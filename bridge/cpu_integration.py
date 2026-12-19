"""Optional VM test. Real 1214 rows + prepared windows, no real Qwen weights or GPU."""
import torch
import os
from pathlib import Path
from address import Layout
from memory import Reader, SHARD, Store
from qwen import Partition, tiny
from experiment import Data, inputs, token_losses


def main():
    torch.set_num_threads(1)
    root=Path(os.environ.get('ENGRAM_BRIDGE_ROOT', '/data')) / 'engram'
    store=Store(root/'dsv41-1214'/SHARD)
    train,ev=[Data(root/'data/v1',s) for s in ('train','eval')]
    assert not {x['doc'] for x in train.meta} & {x['doc'] for x in ev.meta}
    print('PASS manifests and disjoint documents',len(train),len(ev),flush=True)
    part=Partition(tiny(),3)
    part.cfg._experts_implementation='grouped_mm'
    # Only 64 positions, synthetic target vocabulary. No meaning is attached to this loss.
    fake=torch.randint(0,500,(1,65))
    h=part.prefix(fake[:,:-1])
    for arm in ('real','permuted','stitched'):
        f,v=inputs(store,Layout(),train.win[0:1,:64].copy(),train.valid[0:1,:64].copy(),'cpu',arm)
        reader=Reader(32,16,store.wkv() if arm=='stitched' else None,qk=store.gate_product() if arm=='stitched' else None)
        y=part.suffix(h,reader,f,v)
        losses=token_losses(part,y,fake[:,1:],16,64)
        assert torch.isfinite(losses).all() and torch.isfinite(reader.alpha.grad).all()
        assert (reader.value.weight.grad if reader.stitched else reader.alpha.grad).norm()>0
        print('PASS real donor → tiny Qwen grouped experts, forward/backward',arm,flush=True)


if __name__=='__main__':
    main()
