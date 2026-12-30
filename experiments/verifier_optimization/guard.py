"""Single-card bounded launch, fail on interference, terminate only own group."""
import argparse
import json
import os
import signal
import subprocess
import sys
import time
from common import ROOT, PREVIOUS, save, usage


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--name', required=True)
    p.add_argument('--gpu', required=True)
    p.add_argument('command', nargs=argparse.REMAINDER)
    a = p.parse_args()
    cmd = a.command[1:] if a.command[:1] == ['--'] else a.command
    assert cmd
    mapping = dict(line.split(', ') for line in subprocess.check_output(
        ['nvidia-smi', '--query-gpu=index,uuid', '--format=csv,noheader'], text=True).splitlines())
    def processes():
        return [line.split(', ') for line in subprocess.check_output(
            ['nvidia-smi', '--query-compute-apps=gpu_uuid,pid', '--format=csv,noheader'], text=True).splitlines()]
    assert not any(uuid == mapping[a.gpu] for uuid, pid in processes()), 'GPU occupied'
    prior = sum(json.loads((PREVIOUS/'budget.json').read_text())['gpu_hours'].values())
    allowed = min(4.-usage(time.time()), 48.-prior-usage(time.time()))
    assert allowed > 0
    runs = ROOT/'runs'; runs.mkdir(exist_ok=True)
    path = runs/(a.name+'_status.json'); assert not path.exists()
    status = dict(started=time.time(), command=cmd, gpu=a.gpu, gpu_uuid=mapping[a.gpu],
                  allowed_seconds=allowed*3600, prior_gpu_hours=prior)
    save(path, status)
    proc = None
    def stop():
        if proc is not None and proc.poll() is None:
            os.killpg(proc.pid, signal.SIGTERM)
            try: proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL); proc.wait()
    try:
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=a.gpu, PYTHONUNBUFFERED='1',
                   TOKENIZERS_PARALLELISM='false', HF_HUB_DISABLE_PROGRESS_BARS='1')
        with (runs/(a.name+'.log')).open('x') as log:
            proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=log,
                                    stderr=subprocess.STDOUT, start_new_session=True)
            status['pid'] = proc.pid; save(path, status)
            print('START', a.name, proc.pid, flush=True)
            while proc.poll() is None:
                time.sleep(2)
                foreign = []
                for uuid, pid in processes():
                    if uuid != mapping[a.gpu]: continue
                    try:
                        if os.getpgid(int(pid)) != proc.pid: foreign.append(int(pid))
                    except ProcessLookupError: pass
                if foreign or time.time()-status['started'] >= allowed*3600:
                    status['stopped_reason'] = 'interference' if foreign else 'budget'
                    status['foreign_pids'] = foreign; stop(); break
            status['exit_code'] = proc.wait()
    except BaseException as exc:
        status['driver_error'] = repr(exc); stop(); raise
    finally:
        status['ended'] = time.time(); save(path, status)
        save(ROOT/'budget.json', dict(gpu_hours=usage(time.time()), limit=4., prior_gpu_hours=prior))
    print('END', a.name, status['exit_code'], flush=True)
    sys.exit(status['exit_code'])


if __name__ == '__main__': main()
