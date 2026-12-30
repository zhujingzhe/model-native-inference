"""Bounded single-GPU runs with a persistent, conservative GPU-hour ledger."""
import argparse
import os
import signal
import subprocess
import sys
import time
from recovery_common import ROOT, LIMITS, save, budget_usage


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--name', required=True)
    p.add_argument('--stage', choices=LIMITS, required=True)
    p.add_argument('--gpu', default='6')
    p.add_argument('command', nargs=argparse.REMAINDER)
    a = p.parse_args()
    cmd = a.command[1:] if a.command[:1] == ['--'] else a.command
    assert cmd
    runs = ROOT / 'runs'; runs.mkdir(exist_ok=True)
    path = runs / (a.name + '_status.json')
    assert not path.exists(), path
    mapping = dict(line.strip().split(', ') for line in subprocess.check_output(
        ['nvidia-smi', '--query-gpu=index,uuid', '--format=csv,noheader'], text=True).splitlines())
    def processes():
        return subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid',
                                        '--format=csv,noheader'], text=True).splitlines()
    assert all(line.split(', ')[0] != mapping[a.gpu] for line in processes()), 'GPU occupied'
    usage = budget_usage(time.time())
    allowed = min(LIMITS[a.stage] - usage[a.stage], 48. - sum(usage.values()))
    assert allowed > 0, usage
    status = dict(stage=a.stage, gpus=[a.gpu], command=cmd, started=time.time(),
                  gpu_uuid=mapping[a.gpu], limit_seconds=allowed * 3600,
                  accounting='child lifetime, includes CPU loading/compilation, failures included')
    save(path, status)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=a.gpu, HF_HUB_DISABLE_PROGRESS_BARS='1',
               TOKENIZERS_PARALLELISM='false', PYTHONUNBUFFERED='1')
    proc = None
    try:
        with (runs / (a.name + '.log')).open('x') as log:
            proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=log,
                                    stderr=subprocess.STDOUT, start_new_session=True)
            status['pid'] = proc.pid; save(path, status)
            print('START', a.name, proc.pid, 'remaining GPU hours', allowed, flush=True)
            while proc.poll() is None:
                time.sleep(2)
                foreign = []
                for line in processes():
                    uuid, pid = line.strip().split(', ')
                    if uuid != mapping[a.gpu]: continue
                    try:
                        if os.getpgid(int(pid)) != proc.pid: foreign.append(int(pid))
                    except ProcessLookupError: pass
                live_usage = budget_usage(time.time())
                exhausted = (live_usage[a.stage] >= LIMITS[a.stage] or sum(live_usage.values()) >= 48.
                             or time.time() - status['started'] >= status['limit_seconds'])
                if foreign or exhausted:
                    status['stopped_reason'] = 'gpu_interference' if foreign else 'budget'
                    status['foreign_pids'] = foreign
                    os.killpg(proc.pid, signal.SIGTERM)
                    try: proc.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        os.killpg(proc.pid, signal.SIGKILL)
                    break
            status['exit_code'] = proc.wait()
    except BaseException as exc:
        status['driver_error'] = repr(exc)
        if proc is not None and proc.poll() is None:
            os.killpg(proc.pid, signal.SIGTERM)
            try: proc.wait(timeout=15)
            except subprocess.TimeoutExpired: os.killpg(proc.pid, signal.SIGKILL); proc.wait()
        raise
    finally:
        status['ended'] = time.time(); save(path, status)
        save(ROOT / 'budget.json', dict(gpu_hours=budget_usage(time.time()), total_limit=48.))
    print('END', a.name, status['exit_code'], flush=True)
    sys.exit(status['exit_code'])


if __name__ == '__main__': main()
