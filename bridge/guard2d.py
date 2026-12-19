"""Stdlib supervisor. Charge setup, pauses and retries to one allocation clock."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def write(path, text):
    temp = path.with_suffix(path.suffix+'.tmp')
    temp.write_text(text+'\n')
    temp.replace(path)


def supervise(root, started, limit, resume, stages):
    root.mkdir(parents=True, exist_ok=True)
    phase = root/'phaseD'
    phase.mkdir(exist_ok=True)
    log = root/'launch.log'
    receipt = phase/'allocation.json'
    lock = (root/'phaseD.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if not 0 < limit <= 22 or not 0 < started <= time.time()+5:
        raise ValueError('bad cap or start')
    if resume:
        if not log.exists() or json.loads(receipt.read_text())['started'] != started:
            raise ValueError('resume requires original clock and existing Phase D log')
    elif log.exists() or receipt.exists():
        raise ValueError('existing run requires --resume')
    else:
        write(receipt, json.dumps(dict(started=started, rate_usd_hour=5)))
    status = root/'exit-code'
    status.unlink(missing_ok=True)
    # Keep the outer timeout and its kill grace inside the requested cap.
    deadline = started + int(limit*720)
    terminate = deadline - 22

    def reason():
        if any((d/'STOP').exists() for d in (phase, root)):
            return 'operator STOP'
        if time.time() >= terminate:
            return 'time reserve reached'

    def run(logfile):
        for name, command in stages:
            if reason():
                print(reason(), file=logfile, flush=True)
                return 75
            print(time.asctime(time.gmtime()), 'UTC', name, 'limit', limit, 'started', started,
                  file=logfile, flush=True)
            # GNU timeout supervises the entire child process group, including pip,
            # model downloads and workers, even if this supervisor disappears.
            seconds = max(1, int(terminate-time.time()))
            child = subprocess.Popen(['timeout', '--kill-after=20s', f'{seconds}s', *command],
                                     stdout=logfile, stderr=subprocess.STDOUT)
            stop_at = None
            while child.poll() is None:
                why = reason()
                if why and stop_at is None:
                    stop_at = time.time() + (35 if name == 'fit' else 0)
                    print(why, file=logfile, flush=True)
                if stop_at is not None and time.time() >= stop_at:
                    child.terminate()  # timeout forwards TERM to its children
                    child.wait()
                    return 75
                time.sleep(1)
            if stop_at is not None or reason() or child.returncode == 124 or (child.returncode == 137 and time.time() >= terminate-2):
                return 75
            if child.returncode:
                return child.returncode if child.returncode > 0 else 128-child.returncode
        return 0

    with log.open('a') as f:
        rc = run(f)
        print(time.asctime(time.gmtime()), 'UTC exit', rc, file=f)
    write(status, str(rc))
    return rc


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--started', type=int, required=True)
    parser.add_argument('--limit-usd', type=float, required=True)
    parser.add_argument('--resume', action='store_true')
    a = parser.parse_args()
    stages = [('setup', ['bash', 'setup2d.sh']),
              ('fit', ['env', 'HF_HUB_OFFLINE=1', sys.executable, '-u', 'phase2d.py', '--execute',
                       '--started', str(a.started), '--limit-usd', str(a.limit_usd)])]
    sys.exit(supervise(Path(os.environ.get('ENGRAM_BRIDGE_ROOT', '/data')) / 'results', a.started, a.limit_usd, a.resume, stages))
