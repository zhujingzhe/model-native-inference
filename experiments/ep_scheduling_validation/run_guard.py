"""Run one bounded experiment, stopping only our process group on GPU conflict."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


def query(fields, compute=False):
    kind = '--query-compute-apps=' if compute else '--query-gpu='
    output = subprocess.check_output(['nvidia-smi', kind + fields,
                                      '--format=csv,noheader,nounits'], text=True)
    return [[v.strip() for v in line.split(',')] for line in output.strip().splitlines() if line.strip()]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpus', default='2,3')
    parser.add_argument('--seconds', type=int, default=1200)
    parser.add_argument('--status', type=Path, required=True)
    parser.add_argument('command', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    selected = args.gpus.split(',')
    assert 1 <= len(selected) <= 2 and len(set(selected)) == len(selected)
    assert args.seconds <= 1200 and args.seconds > 0
    command = args.command[1:] if args.command[:1] == ['--'] else args.command
    assert command
    devices = {}
    for index, uuid, used, util in query('index,uuid,memory.used,utilization.gpu'):
        if index in selected:
            if int(used) > 32 or int(util) > 5:
                raise RuntimeError(f'GPU {index} not idle: memory={used}, util={util}')
            devices[uuid] = index
    assert len(devices) == len(selected)
    assert not [row for row in query('gpu_uuid,pid', True) if row[0] in devices]
    args.status.parent.mkdir(parents=True, exist_ok=True)
    logfile = args.status.with_suffix('.log')
    assert not args.status.exists() and not logfile.exists(), 'Refusing to replace prior evidence'
    started = time.time()
    state = dict(started=started, command=command, gpus=selected, uuids=devices,
                 max_seconds=args.seconds, log=str(logfile), state='running')
    args.status.write_text(json.dumps(state, indent=2) + '\n')
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=args.gpus, PYTHONDONTWRITEBYTECODE='1',
               OMP_NUM_THREADS='4', HF_HUB_OFFLINE='1', TOKENIZERS_PARALLELISM='false')
    reason = None
    with logfile.open('x') as stream:
        process = subprocess.Popen(command, env=env, stdout=stream, stderr=subprocess.STDOUT,
                                   start_new_session=True)
        try:
            while process.poll() is None:
                if time.time() - started > args.seconds:
                    reason = 'wall_clock_limit'
                else:
                    conflicts = []
                    for uuid, pid_text in query('gpu_uuid,pid', True):
                        if uuid in devices and pid_text.isdigit():
                            try:
                                if os.getpgid(int(pid_text)) != process.pid:
                                    detail = subprocess.run(
                                        ['ps', '-p', pid_text, '-o', 'pid,ppid,pgid,etimes,args'],
                                        capture_output=True, text=True, check=False).stdout.strip()
                                    conflicts.append([devices[uuid], int(pid_text), detail])
                            except ProcessLookupError:
                                pass
                    if conflicts:
                        reason = f'external_gpu_process: {conflicts}'
                if reason:
                    break
                time.sleep(2)
        except BaseException as exc:
            reason = f'guard_interrupted: {type(exc).__name__}'
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
            code = process.wait()
    ended = time.time()
    state.update(ended=ended, exit_code=code, stop_reason=reason, state='finished',
                 reserved_gpu_hours=(ended - started) * len(selected) / 3600)
    args.status.write_text(json.dumps(state, indent=2) + '\n')
    print(json.dumps(state, indent=2), flush=True)
    sys.exit(code if code else int(reason is not None))


if __name__ == '__main__':
    main()
