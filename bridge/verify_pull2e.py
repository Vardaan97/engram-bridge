"""Offline operator check for a retrieved 2E snapshot or full archive. No extraction."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import tarfile

ORDER = [(311,'combined-real'), (311,'qwen-only'), (311,'combined-permuted'), (457,'qwen-only')]


def verify(path, full=False):
    hashes, records = {}, {}
    with tarfile.open(path, 'r|gz') as tar:
        for member in tar:
            if not member.isfile():
                continue
            name = member.name.removeprefix('./')
            if name in hashes:
                raise ValueError('duplicate archive entry '+name)
            with tar.extractfile(member) as f:
                digest = sha256()
                if name.endswith('.done.json') or name in (
                    'exit-code','phaseE/spec.json','phaseE/parity.json','phaseE/primary.json',
                    'phaseE/complete.json','phaseE/reference.json'):
                    data = f.read()
                    digest.update(data)
                    records[name] = json.loads(data)
                else:
                    for chunk in iter(lambda:f.read(1024*1024),b''):
                        digest.update(chunk)
                hashes[name] = digest.hexdigest()
    if 'launch.log' not in hashes:
        raise ValueError('missing launch log')
    finished = []
    for seed,arm in ORDER:
        base = f'phaseE/seed-{seed}/{arm}'
        if base+'.done.json' not in records:
            break
        r = records[base+'.done.json']['receipt']
        if (r['seed'],r['arm'],r['spec']) != (seed,arm,hashes['phaseE/spec.json']):
            raise ValueError('wrong receipt '+base)
        for file,digest in r['files'].items():
            if not full and file.endswith('.pt'):
                continue
            if hashes.get(base+'/'+file) != digest:
                raise ValueError('missing or damaged '+base+'/'+file)
        finished.append((seed,arm))
    print('Verified arm files',finished,'exit',records.get('exit-code','pending'))
    if records.get('exit-code') != 0:
        print('Partial snapshot only. Check for a saved primary after the first two arms.')
        return
    if finished != ORDER or not records['phaseE/parity.json']['passed']:
        raise ValueError('missing arms or failed parity')
    if records['phaseE/spec.json']['prereg'] != sha256(Path(__file__).with_name('PREREG-2E.md').read_bytes()).hexdigest():
        raise ValueError('preregistration mismatch')
    point = records['phaseE/primary.json']
    if (point['seed'],point['comparison'],point['labels'],point['documents'],point['success']) != (
            311, 'combined-real minus qwen-only', 824320, 696, point['ci95_delta_nll'][1]<0):
        raise ValueError('invalid primary')
    for name in ('combined-qa','screen-nll','confirm-nll','two-seed-qa','two-seed-nll',
                 'control-drift','complete','reference','budget'):
        if 'phaseE/'+name+'.json' not in hashes:
            raise ValueError('missing '+name)
    if full and len([k for k in hashes if k.endswith('.pt')]) != 3:
        raise ValueError('expected three new checkpoints')
    print('Verified completed run. Reference replay completed',records['phaseE/complete.json']['replay'])


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('archive',type=Path)
    p.add_argument('--full',action='store_true')
    a = p.parse_args()
    verify(a.archive,a.full)
