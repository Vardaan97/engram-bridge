"""Exercise the sealed source archive and supervisor locally with no network tools."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import time

from guard2c import supervise


def check(tmp):
    home = Path(__file__).resolve().parent
    env = dict(os.environ, PATH=f'{tmp}:/usr/bin:/bin', TMPDIR=str(tmp),
               STARTED=str(int(time.time())), CALLS=str(tmp/'calls'))
    # A shell function intercepts all client invocations. Use a stripped PATH too.
    mock = tmp/'mock.sh'
    mock.write_text("""hf() {
  printf '%s\\n' "$*" >> "$CALLS"
  if [[ "$2" == cp ]]; then test -s "$3"; fi
}
export -f hf
""")
    env['BASH_ENV'] = str(mock)
    def launch(*args, expected=0):
        cmd = ['/bin/bash', 'phase2c_hf.sh', 'fixture', *args]
        assert subprocess.run(cmd, cwd=home, env=env).returncode == expected
    for script in ('setup2c.sh','bundle2c.sh','phase2c_hf.sh','launch2c.sh'):
        subprocess.run(['/bin/bash','-n',script],cwd=home,check=True)
    launch('--limit-usd', '15.01', expected=2)
    launch('--limit-usd', 'nan', expected=2)
    launch('--limit-usd', '0', expected=2)
    assert not (tmp/'calls').exists()
    launch()
    launch('--resume', '--limit-usd', '12')
    calls = (tmp/'calls').read_text().splitlines()
    assert sum(row.startswith('sandbox cp ') for row in calls) == 2
    assert sum(row.startswith('sandbox spawn ') for row in calls) == 2
    assert calls[-1].endswith('--limit-usd 12 --resume')
    print('PASS syntax, local transport mock, invalid caps, fresh and resume, no resume copies')
    source = tmp/'bundle.tgz'
    subprocess.run(['bash','bundle2c.sh',str(source)],cwd=home,check=True)
    with tarfile.open(source) as archive:
        names = archive.getnames()
        assert all(n.endswith(('.py','.sh')) or n in ('checks/phase2-manifest.json','checks/phase2.sha256') for n in names)
        assert {'phase2c.py','launch2c.sh','setup2c.sh','guard2c.py','smoke2c.py'} <= set(names)
        print('PASS source allowlist', len(names), 'files')
    # macOS has no GNU timeout. Validate its argv and run only local fixture commands.
    stub = tmp/'timeout'
    stub.write_text('#!/bin/sh\n[ "$1" = "--kill-after=20s" ] || exit 98\nshift 2\nexec "$@"\n')
    stub.chmod(0o700)
    os.environ['PATH'] = str(tmp)+os.pathsep+os.environ['PATH']
    root = tmp/'results'
    started = int(time.time())
    stages = [('setup', [sys.executable, '-c', "print('staged')"])]
    assert supervise(root, started, 1, False, stages) == 0
    for stamp, resume in ((started+1, True), (started, False)):
        try:
            supervise(root, stamp, 1, resume, stages)
            raise AssertionError('relaunch accepted')
        except ValueError:
            pass
    (root/'STOP').touch()
    assert supervise(root, started, 1, True, stages) == 75
    (root/'STOP').unlink()
    assert supervise(root, started, 1, True, stages) == 0
    assert json.loads((root/'phaseC/allocation.json').read_text())['started'] == started
    assert (root/'launch.log').read_text().count('staged') == 2
    assert supervise(tmp/'expired', started-800, 1, False, stages) == 75
    assert (tmp/'expired/exit-code').read_text().strip() == '75'
    assert supervise(tmp/'midstage', started, 1, False,
                     [('setup',[sys.executable,'-c',f"import time;open('{tmp}/midstage/STOP','w').close();time.sleep(10)"])]) == 75
    failed = tmp/'failed-canary'
    assert supervise(failed, started, 1, False, [
        ('fit', [sys.executable, '-c', "raise RuntimeError('canary failed')"])]) == 1
    assert (failed/'exit-code').read_text().strip() == '1'
    print('PASS supervisor propagates failed fit as exit 1, distinct from STOP 75')
    print('PASS persisted allocation, unchanged resume clock, exit codes, STOP before/during staging')


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as t:
        check(Path(t))
