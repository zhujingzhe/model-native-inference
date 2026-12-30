"""Single idle-card guard. No changes to GPU state or to other jobs."""
import argparse
import csv
import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / 'results'
LIMIT = 3600


def command(*args):
    return subprocess.check_output(['nvidia-smi', *args], text=True, timeout=12)


def smi(kind, fields):
    return list(csv.reader(command('--query-' + kind + '=' + fields,
                                   '--format=csv,noheader,nounits').splitlines(),
                           skipinitialspace=True))


def processes():
    return [(uuid, int(pid)) for uuid, pid in smi('compute-apps', 'gpu_uuid,pid')]


def snapshot():
    devices = smi('gpu', 'index,uuid,name,memory.used,memory.total,utilization.gpu,driver_version')
    procs = processes()
    visible = os.environ.get('CUDA_VISIBLE_DEVICES')
    rows = []
    for index, uuid, name, mem, total, util, driver in devices:
        if visible is not None and not {index, uuid}.intersection(visible.split(',')):
            continue
        if 'H100' not in name or not all(v.isdigit() for v in (mem, total, util)):
            continue
        n = sum(u == uuid for u, _ in procs)
        rows.append(dict(index=int(index), uuid=uuid, name=name, driver=driver, used=int(mem),
                         total=int(total), util=int(util), contexts=n,
                         free=n == 0 and int(mem) <= 256 and int(util) <= 3 and int(total) >= 70000))
    return rows


def save(path, val):
    with path.open('x') as f:
        json.dump(val, f, ensure_ascii=False, indent=2)
        f.write('\n')


def now():
    return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(timespec='seconds')


def choose(wait, logfile):
    deadline = time.monotonic() + wait
    idle_since = {}
    while True:
        rows = snapshot()
        if not rows:
            raise RuntimeError('No visible eligible H100 devices')
        free = {r['uuid'] for r in rows if r['free']}
        with logfile.open('a') as f:
            f.write(json.dumps(dict(time=now(), cards=rows)) + '\n')
        # Two inter-job gaps closed in under seven seconds before CUDA was
        # initialized. Require a sustained idle interval before trying again.
        tick = time.monotonic()
        idle_since = {u: idle_since.get(u, tick) for u in free}
        ready = [r for r in rows if tick-idle_since.get(r['uuid'], tick) >= 20]
        if ready:
            return min(ready, key=lambda r: idle_since[r['uuid']])
        if time.monotonic() >= deadline:
            return None
        time.sleep(4 if free else 12)


def usage():
    seconds = 0.
    for start in RESULTS.glob('run_*/start.json'):
        end = start.with_name('end.json')
        if not end.exists():
            raise RuntimeError(f'Unclosed previous worker at {start}')
        seconds += json.loads(end.read_text())['seconds']
    return seconds


def stop(p):
    if p and p.poll() is None:
        # Only this invocation's single local child is ever signalled.
        p.terminate()
        try:
            p.wait(timeout=5)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()


def prepare(wait, out, cmd, env):
    """Import torch on CPU only during a candidate interval. Child blocks on stdin."""
    deadline = time.monotonic()+wait
    with (out / 'availability.jsonl').open('x') as avail, (out / 'cpu_prepare.log').open('x') as log:
        def check():
            rows = snapshot()
            if not rows:
                raise RuntimeError('No eligible H100 devices')
            avail.write(json.dumps(dict(time=now(), cards=rows))+'\n')
            avail.flush()
            return [r for r in rows if r['free']]
        while time.monotonic() < deadline:
            free = check()
            if not free:
                time.sleep(12)
                continue
            card = free[0]
            tag = card['uuid']
            print(now(), 'CPU import for candidate', card['index'], file=log, flush=True)
            p = None
            try:
                p = subprocess.Popen(cmd, cwd=ROOT, env=dict(env, CUDA_VISIBLE_DEVICES=tag),
                    stdin=subprocess.PIPE, stdout=log, stderr=subprocess.STDOUT)
                time.sleep(3)
                current = [r for r in check() if r['uuid'] == tag]
                if p.poll() is not None:
                    raise RuntimeError('CPU preparation failed')
                if current:
                    return current[0], p
                print(now(), 'not idle on recheck, no CUDA work', file=log, flush=True)
                stop(p)
                p.stdin.close()
            except BaseException:
                stop(p)
                raise
    return None, None


def execute(a):
    out = RESULTS / a.run
    budget = LIMIT - usage() - 10
    if budget <= 0:
        raise RuntimeError('GPU cost limit exhausted')
    out.mkdir()
    worker = 'prepared.py' if a.prepare else 'gpu.py'
    cmd = [sys.executable, '-B', '-u', str(ROOT / worker), '--out', str(out)]
    if a.resume:
        cmd.extend(['--resume', *a.resume])
    if a.phase != 'collect':
        cmd.extend(['--phase', a.phase])
    save(out / 'invocation.json', dict(time=now(), argv=sys.argv, worker=cmd,
         files={f.name: hashlib.sha256(f.read_bytes()).hexdigest()
                for f in [ROOT / 'PROTOCOL.md', *sorted(ROOT.glob('*.py'))]}))
    print(now(), 'waiting for idle H100', out, flush=True)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', HF_HUB_OFFLINE='1', HF_HUB_DISABLE_PROGRESS_BARS='1',
               TOKENIZERS_PARALLELISM='false', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4',
               OPENBLAS_NUM_THREADS='1', TRANSFORMERS_VERBOSITY='error')
    p = None
    if a.prepare:
        card, p = prepare(a.wait_seconds, out, cmd, env)
    else:
        card = choose(a.wait_seconds, out / 'availability.jsonl')
    if card is None:
        save(out / 'no_start.json', dict(time=now(), reason='no idle H100'))
        return 75
    uuid = card['uuid']
    env['CUDA_VISIBLE_DEVICES'] = uuid
    started = time.monotonic()
    status = dict(card=card, start=now(), available_s=budget)
    try:
        save(out / 'start.json', status)
        with (out / 'worker.log').open('x') as log:
            if a.prepare:
                print('See cpu_prepare.log for stdout/stderr of this same child', file=log, flush=True)
                p.stdin.write(b'RUN\n')
                p.stdin.close()
            else:
                p = subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, env=env)
            status['pid'] = p.pid
            print(now(), 'start GPU', card['index'], 'pid', p.pid, flush=True)
            seen = False
            while p.poll() is None:
                if time.monotonic() - started > budget:
                    status['stop'] = 'budget'
                    break
                gpu_pids = [pid for u, pid in processes() if u == uuid]
                if p.pid in gpu_pids:
                    seen = True
                if any(pid != p.pid for pid in gpu_pids):
                    status['stop'] = 'GPU also in use by another process'
                    break
                try:
                    p.wait(timeout=.5 if time.monotonic()-started < 30 else 2)
                except subprocess.TimeoutExpired:
                    pass
            status['observed_on_gpu'] = seen
    except BaseException as exc:
        status['error'] = repr(exc)
        raise
    finally:
        stop(p)
        status.update(end=now(), seconds=time.monotonic() - started, exit_code=p.returncode if p else None)
        save(out / 'end.json', status)
        print(now(), 'end', status, 'gpu_hours', usage()/3600, flush=True)
        if p:
            save(out / 'release.json', dict(time=now(), child_exited=p.poll() is not None,
                 no_worker_context=all(pid != p.pid for u, pid in processes() if u == uuid)))
    return 1 if status.get('stop') else p.returncode


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', required=True)
    parser.add_argument('--prepare', action='store_true')
    parser.add_argument('--phase', choices=['collect', 'replay'], default='collect')
    parser.add_argument('--resume', nargs='+')
    parser.add_argument('--wait-seconds', type=int, default=3600)
    a = parser.parse_args()
    assert all(re.fullmatch('run_[0-9]{3}', x) for x in [a.run, *(a.resume or [])])
    assert 0 < a.wait_seconds <= 86400
    if not (ROOT / 'gpu.py').exists():
        raise RuntimeError('Missing worker')
    RESULTS.mkdir(exist_ok=True)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    with (RESULTS / '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return execute(a)


if __name__ == '__main__':
    sys.exit(main())
