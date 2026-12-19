"""Is the leading change actually aligned to the marginal table mean? CPU only."""
from address import Layout
import torch
import numpy as np
from memory import Store,SHARD,rms
import os
from pathlib import Path
store=Store(Path(os.environ.get('ENGRAM_BRIDGE_ROOT', '/data')) / 'engram/dsv41-1214'/SHARD)
directions=torch.from_numpy(np.load('top-directions.npy'))
layout=Layout()
rng=np.random.default_rng(309)
avg=[]
for _ in range(2):
    rows=rng.integers(0,layout.mod,size=(4096,24))+layout.offset
    mu=rms(store.gather(rows)).mean(0).flatten()
    avg.append(torch.nn.functional.normalize(mu,dim=0))
print('per-head mean split stability',float(avg[0]@avg[1]))
print('absolute cosines of top changes vs estimated table mean',
      (directions@torch.nn.functional.normalize(avg[0]+avg[1],dim=0)).abs().tolist())
