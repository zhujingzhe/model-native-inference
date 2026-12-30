"""Bound one local probe; terminate only its process group on conflict/timeout."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


def query(args):
    return subprocess.check_output(['nvidia-smi', *args], text=True).strip().splitlines()


def processes():
    found = []
    for row in query(['--query-compute-apps=gpu_uuid,pid', '--format=csv,noheader,nounits']):
        parts = [s.strip() for s in row.split(',')]
        if len(parts) == 2 and parts[1].isdigit():
            found.append((parts[0], int(parts[1])))
    return found


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpus', default='2,3')
    parser.add_argument('--seconds', type=int, default=1200)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--unmarked-graph', action='store_true')
    args = parser.parse_args()
    chosen = args.gpus.split(',')
    assert len(chosen) == 2 and len(set(chosen)) == 2
    uuids = {}
    for row in query(['--query-gpu=index,uuid,memory.used,utilization.gpu', '--format=csv,noheader,nounits']):
        index, uuid, used, util = [s.strip() for s in row.split(',')]
        if index in chosen:
            if int(used) > 32 or int(util) > 5:
                raise RuntimeError(f'GPU {index} is not idle: {row}')
            uuids[uuid] = index
    assert len(uuids) == 2
    assert not [(uuid, pid) for uuid, pid in processes() if uuid in uuids]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    assert not args.out.exists()
    logfile = args.out.parent / (args.out.name + '.log')
    status = args.out.parent / (args.out.name + '_status.json')
    assert not status.exists()
    command = [sys.executable, '-u', str(Path(__file__).with_name('probe.py')), '--out', str(args.out)]
    if args.unmarked_graph:
        command.append('--unmarked-graph')
    environment = dict(os.environ, CUDA_VISIBLE_DEVICES=args.gpus, PYTHONDONTWRITEBYTECODE='1',
                       OMP_NUM_THREADS='4', HF_HUB_OFFLINE='1')
    started = time.time()
    state = dict(started=started, gpus=chosen, command=command, max_seconds=args.seconds)
    status.write_text(json.dumps(state, indent=2) + '\n')
    reason = None
    with logfile.open('x') as log:
        process = subprocess.Popen(command, env=environment, stdout=log, stderr=subprocess.STDOUT,
                                   start_new_session=True)
        while process.poll() is None:
            if time.time() - started > args.seconds:
                reason = 'wall-clock budget reached'
            else:
                conflicts = []
                for uuid, pid in processes():
                    if uuid in uuids:
                        try:
                            if os.getpgid(pid) != process.pid:
                                conflicts.append([uuids[uuid], pid])
                        except ProcessLookupError:
                            pass
                if conflicts:
                    reason = f'external compute process detected: {conflicts}'
            if reason:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                break
            time.sleep(2)
        code = process.wait()
    ended = time.time()
    state.update(ended=ended, exit_code=code, stop_reason=reason,
                 reserved_gpu_hours=(ended - started) * len(chosen) / 3600)
    status.write_text(json.dumps(state, indent=2) + '\n')
    print(json.dumps(state, indent=2), flush=True)
    raise SystemExit(code if code else int(reason is not None))


if __name__ == '__main__':
    main()
