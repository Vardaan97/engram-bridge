"""Synthetic private archive checks, including truncation and corrupted files."""
from hashlib import sha256
import io
import json
from pathlib import Path
import tarfile
import tempfile

from verify_pull2e import ORDER, verify


def archive(path, steps=4, full=False, damage=False):
    spec = dict(prereg=sha256(Path(__file__).with_name('PREREG-2E.md').read_bytes()).hexdigest())
    with tarfile.open(path,'w:gz') as tar:
        def add(name, item):
            data = json.dumps(item).encode()
            member = tarfile.TarInfo('./'+name)
            member.size = len(data)
            tar.addfile(member,io.BytesIO(data))
            return sha256(data).hexdigest()
        sig = add('phaseE/spec.json',spec)
        add('launch.log','fixture')
        for seed,arm in ORDER[:steps]:
            base = f'phaseE/seed-{seed}/{arm}'
            files = {'qa-records.json':add(base+'/qa-records.json',[])}
            if full and (seed,arm)!=(311,'qwen-only'):
                files['checkpoint.pt'] = add(base+'/checkpoint.pt','fixture')
            if damage:
                files['qa-records.json'] = 'invalid'
            add(base+'.done.json',dict(receipt=dict(seed=seed,arm=arm,spec=sig,files=files)))
        if steps==4:
            add('exit-code',0)
            add('phaseE/parity.json',dict(passed=True))
            add('phaseE/primary.json',dict(seed=311,comparison='combined-real minus qwen-only',
                labels=824320,documents=696,success=False,ci95_delta_nll=[-1,1]))
            for name in ('combined-qa','screen-nll','confirm-nll','two-seed-qa','two-seed-nll',
                         'control-drift','complete','reference','budget'):
                add('phaseE/'+name+'.json',dict(replay=True))


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)/'fixture.tar.gz'
        for steps,full in [(2,False),(4,False),(4,True)]:
            archive(path,steps,full)
            verify(path,full)
        archive(path,damage=True)
        try:
            verify(path)
            raise AssertionError('damaged archive accepted')
        except ValueError as err:
            assert 'missing or damaged' in str(err)
        print('PASS synthetic partial, metrics and full archives. Corruption rejected.')
