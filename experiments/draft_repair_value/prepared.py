"""CPU import stage. Parent binds one UUID; no CUDA initialization before final check."""
import argparse
import os
from pathlib import Path
import sys

from guard import snapshot, now, save
import torch


def start():
    assert not torch.cuda.is_initialized()
    if sys.stdin.readline().strip() != 'RUN':
        return 75
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument('--out', type=Path, required=True)
    args, _ = p.parse_known_args()
    rows = snapshot()
    save(args.out / 'before_cuda.json', dict(time=now(), cards=rows))
    if len(rows) != 1 or not rows[0]['free'] or rows[0]['uuid'] != os.environ['CUDA_VISIBLE_DEVICES']:
        print('Final check declined, no CUDA work')
        return 75
    torch.cuda.set_device(0)
    assert torch.cuda.device_count() == 1
    actual = str(torch.cuda.get_device_properties(0).uuid)
    assert actual.removeprefix('GPU-') == rows[0]['uuid'].removeprefix('GPU-')
    print('CUDA ready', now(), rows[0]['index'])
    from gpu import main
    main()
    return 0


if __name__ == '__main__':
    sys.exit(start())
