"""Files shared between the offline checks and guarded GPU execution."""
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WORKSPACE = ROOT.parents[3]
RESULTS = ROOT / 'results'
C04 = ROOT.parent / '类别草稿恢复'
DATA = C04 / 'data/dataset.json'
MODEL = WORKSPACE / 'models/Qwen3-8B'
SEED = 100201
CAP = 4096


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    if path.exists():
        raise FileExistsError(path)
    tmp = path.with_name(path.name + '.part')
    with tmp.open('x') as f:
        json.dump(data, f, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
        f.write('\n')
    # Publish only a fully written file within this worker's new run directory.
    os.rename(tmp, path)


def selected():
    rows = read(DATA)['validation']
    domains = [[r for r in rows if r['category'] == d][:8] for d in ('math', 'code')]
    subset = [r for pair in zip(*domains) for r in pair]
    assert len(set(r['id'] for r in subset)) == 16
    assert all(r['split'] == 'validation' for r in subset)
    return subset


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def traces(out, rows):
    result = []
    for i, row in enumerate(rows):
        obj = read(out / f'q{i:02d}.json')
        if 'source' in obj:
            obj = read(RESULTS / obj['source'] / f'q{i:02d}.json')
        assert row['id'] == obj['id']
        result.append(obj)
    return result
