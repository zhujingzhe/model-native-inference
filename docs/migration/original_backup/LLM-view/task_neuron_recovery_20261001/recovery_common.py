"""New-run paths; prior experiments are read-only dependencies."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / 'task_neuron_specialization_20261001'
PRIOR = ROOT.parent / 'sparse_draft_probe'
sys.path.insert(0, str(PRIOR))
MODEL = '/data1/hf_models/Qwen3-8B'
PYTHON = '/data1/workspace/jingzhe/miniconda3/envs/llm_infer/bin/python'
LIMITS = dict(A=6., B=4., C=24., D=10., reserve=4.)


def save(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n')


def regression_rows():
    return json.loads((SOURCE / 'data/reserved_test.json').read_text())['test']


def first_difference(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return min(len(a), len(b)) if len(a) != len(b) else None


def budget_usage(now):
    usage = {k: 0. for k in LIMITS}
    for path in (ROOT / 'runs').glob('*_status.json'):
        r = json.loads(path.read_text())
        if 'started' in r:
            usage[r['stage']] += (r.get('ended', now) - r['started']) / 3600 * len(r['gpus'])
    return usage
