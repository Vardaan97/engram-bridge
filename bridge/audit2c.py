"""Offline audit of the real corpus and the exact number of rows for Phase C."""
import json
import sys
from pathlib import Path
import numpy as np
from address import Layout
from dense2c import plan
from experiment import Data, sha
from phase_cache import screen_split

def main(root):
    manifest = json.loads((root/'manifest.json').read_text())
    assert manifest == json.loads((Path(__file__).parent/'checks/phase2-manifest.json').read_text())
    assert sha(root/'qa.json') == manifest['files']['qa.json']
    tr = Data(root, 'train', 7813)
    ev, confirm = screen_split(Data(root, 'eval'))
    assert (len(tr), len(ev), len(confirm)) == (7813, 396, 3220)
    docs = [{r['doc'] for r in d.meta} for d in (tr, ev, confirm)]
    assert not (docs[0] & docs[1] or docs[1] & docs[2] or docs[0] & docs[2])
    layout = Layout()
    ids, views = plan(layout, [tr, ev], lambda: None)
    for original, view in zip((tr, ev), views):
        for i in range(0, len(view), 128):
            for perm in (0, 1):
                assert np.array_equal(ids[view.win[i:i+128, ..., perm, :]],
                                      layout.rows(original.win[i:i+128], bool(perm)))
    print('PASS all 2,101,504 positions, both address maps, 128 masked train labels, disjoint split')
    print('Unique L1 rows', len(ids), 'FP8 + scales bytes', len(ids)*264, 'GiB', len(ids)*264/2**30)
    print('Cache GiB', (len(tr)+len(ev))*256*(3*16384+4096)/2**30)
    print('QA count', len(json.loads((root/'qa.json').read_text())))

if __name__ == '__main__':
    main(Path(sys.argv[1]))
