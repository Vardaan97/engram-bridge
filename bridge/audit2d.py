"""Offline v3 split and exhaustive L1 address audit. No model or scores."""
import json
import sys
from pathlib import Path

import numpy as np

from address import Layout
from dense2c import plan
from experiment import Data, sha
from phase_cache import screen_split


def corpus(root):
    manifest = json.loads((root/'manifest.json').read_text())
    if manifest != json.loads((Path(__file__).parent/'checks/phase2-manifest.json').read_text()):
        raise ValueError('requires the clean Phase 2 archive')
    if sha(root/'qa.json') != manifest['files']['qa.json']:
        raise ValueError('QA digest mismatch')
    qa = json.loads((root/'qa.json').read_text())
    tr = Data(root, 'train', 23438)
    screen, confirm = screen_split(Data(root, 'eval'))
    splits = tr, screen, confirm
    docs = [{r['doc'] for r in d.meta} for d in splits]
    if any(d.ids.shape[1] != 257 for d in splits) or tuple(map(len, splits)) != (23438,396,3220):
        raise ValueError('incorrect record counts')
    if (len(docs[1]), len(docs[2]), len(qa)) != (102,696,512):
        raise ValueError('incorrect document or QA count')
    if docs[0] & docs[1] or docs[0] & docs[2] or docs[1] & docs[2]:
        raise ValueError('overlapping documents')
    print('Verified disjoint train, screen, confirm. Records', list(map(len,splits)),
          'documents', list(map(len,docs)), 'QA', len(qa), flush=True)
    return splits, qa


def audit(root):
    splits, _ = corpus(root)
    layout = Layout(1)
    ids, views = plan(layout, splits, lambda: None)
    for label, data, view in zip(('train','screen','confirm'), splits, views):
        for i in range(0,len(data),128):
            sl = slice(i,i+128)
            for perm in (0,1):
                np.testing.assert_array_equal(ids[view.win[sl,...,perm,:]], layout.rows(data.win[sl],bool(perm)))
        print('PASS', label, len(data)*256, 'positions both maps, all 24 heads')
    # Exercise actual confirmation histories against synthetic row bytes. Give
    # each sampled global address a deterministic location in a tiny FP8 file.
    # Reindex only the used IDs, without allocating the 101 GB donor shard.
    from tempfile import TemporaryDirectory
    import torch
    from types import SimpleNamespace
    from dense2c import Dense
    from smoke import FixtureStore
    pick = np.linspace(0,len(splits[2])-1,16,dtype=int)
    sampled, inverse = np.unique(views[2].win[pick], return_inverse=True)
    selected = ids[sampled]
    with TemporaryDirectory() as tmp:
        fixture = FixtureStore(Path(tmp))
        source = fixture.store
        table = SimpleNamespace(parts=[(layout,source)], wkv=fixture.wkv,
                                gate_product=lambda:torch.ones(4,16))
        # Build a packed CPU dictionary from the memmap, repeating its 1031
        # rows by global address. Every sample uses the production L1 layout.
        dense = Dense(table,np.arange(source.rows,dtype=np.int32),'cpu',lambda:None)
        dense.packed = dense.packed[torch.from_numpy((selected%source.rows).astype(np.int64))]
        mapped = inverse.reshape(views[2].win[pick].shape).astype(np.int32)
        for perm in (False,True):
            for j,i in enumerate(pick):
                expected = source.gather(layout.rows(splits[2].win[i],perm)%source.rows)
                actual = dense.read(mapped[j],perm,'cpu')
                assert torch.equal(actual.view(torch.uint16),expected.view(torch.uint16))
    print('PASS 16 actual confirmation windows, both full L1 maps, synthetic FP8 memmap BF16 bits')
    print('L1 union', len(ids), 'packed bytes', len(ids)*264, 'GPU GiB', len(ids)*264/2**30)
    print('Host GiB maps, ids, transient inverse', sum(v.win.nbytes for v in views)/2**30,
          ids.nbytes/2**30, int(layout.mod.sum())*4/2**30)
    print('Disk cache GiB',sum(map(len,splits))*256*20480/2**30)
    print('PASS full corpus round trip, including final 128 positions masked after shuffle')


if __name__ == '__main__':
    audit(Path(sys.argv[1]))
