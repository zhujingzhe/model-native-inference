"""Account for guarded reservations, including failed/interrupted jobs."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--results', type=Path, default=Path(__file__).parent / 'results')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    assert not args.out.exists()
    jobs, events = [], []
    for path in sorted(args.results.glob('*_status.json')):
        state = json.loads(path.read_text())
        if state['state'] != 'finished':
            raise RuntimeError(f'Unfinished guarded job: {path}')
        duration = state['ended'] - state['started']
        cost = duration * len(state['gpus']) / 3600
        events.extend([(state['started'], len(state['gpus'])),
                       (state['ended'], -len(state['gpus']))])
        assert len(state['gpus']) <= 2 and abs(cost - state['reserved_gpu_hours']) < 1e-9
        jobs.append(dict(status=str(path.relative_to(args.results)), gpus=state['gpus'],
                         seconds=duration, gpu_hours=cost, exit_code=state['exit_code'],
                         stop_reason=state['stop_reason']))
    guarded = sum(row['gpu_hours'] for row in jobs)
    active = peak = 0
    for _, delta in sorted(events):
        active += delta
        peak = max(peak, active)
    assert peak <= 2, 'Concurrent reservation exceeded the protocol'
    # The first failing CPU-only test accidentally lazy-initialized CUDA. No
    # compute experiment ran there; conservatively charge ten GPU-seconds.
    allowance = 10 / 3600
    result = dict(jobs=jobs, guarded_reserved_gpu_hours=guarded,
                  cpu_test_cuda_context_allowance_gpu_hours=allowance,
                  conservative_accounted_gpu_hours=guarded + allowance,
                  peak_reserved_gpus=peak,
                  cap_gpu_hours=4, within_cap=guarded + allowance <= 4,
                  note='Reservation wall time, not SM utilization; failed jobs included. '
                       'Startup refusal before GPU launch costs zero guarded GPU hours.')
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
