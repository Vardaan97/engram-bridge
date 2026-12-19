"""Layer-specific row stores. No access to the network during fit or evaluation."""
from pathlib import Path
import torch
import numpy as np
from address import Layout
from memory import Store, rms

SHARDS={1:'model-00047-of-00048.safetensors',14:'model-00048-of-00048.safetensors'}
DIGESTS={1:'d2f2b00b1913d0c508acee1c04051c648ce9dcf4e0328702fc5f0ed4d14dc7bf',
         14:'56f2a0e34e77d02ced3a9a25569283b1836dd0480faeb5c26811d9fdb70e9ead'}


def layers(which):
    return {'1':(1,),'14':(14,),'both':(1,14)}[str(which)]


class Tables:
    def __init__(self,root,which):
        self.parts=[]
        for layer in layers(which):
            receipt=Path(root)/('sha256.txt' if layer==1 else 'sha256-14.txt')
            if receipt.read_text().split()[0]!=DIGESTS[layer]:
                raise ValueError(f'wrong digest for layer {layer}')
            layout=Layout(layer)
            self.parts.append((layout,Store(Path(root)/SHARDS[layer],expected_rows=int(layout.mod.sum()),layer=layer)))

    def read(self,windows,permuted,device):
        out=None
        for layout,store in self.parts:
            x=store.gather(layout.rows(windows,permuted),device)
            if len(self.parts)==1:
                return x
            x=rms(x)
            out=x if out is None else out+x
        return (out/len(self.parts)**0.5).bfloat16()

    def wkv(self):
        if len(self.parts)!=1:
            raise ValueError('stitched arms require one donor layer')
        return self.parts[0][1].wkv()

    def gate_product(self):
        return self.parts[0][1].gate_product()

    def projected_mean(self,wkv):
        # Uniform within each prime-sized head, reproducible for both controls.
        layout,store=self.parts[0]
        rng=np.random.default_rng(309)
        rows=rng.integers(0,layout.mod,size=(4096,24))+layout.offset
        avg=store.gather(rows).float().mean(0).flatten()
        return (wkv.float()@avg).reshape(5,-1)
