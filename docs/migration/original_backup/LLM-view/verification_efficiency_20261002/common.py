import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PREVIOUS = ROOT.parent / 'task_neuron_recovery_20261001'
sys.path.insert(0, str(PREVIOUS))
from recovery_common import MODEL, SOURCE, save, regression_rows, first_difference


def usage(now):
    hours = 0.
    for p in (ROOT / 'runs').glob('*_status.json'):
        r = json.loads(p.read_text())
        hours += (r.get('ended', now) - r['started']) / 3600
    return hours
