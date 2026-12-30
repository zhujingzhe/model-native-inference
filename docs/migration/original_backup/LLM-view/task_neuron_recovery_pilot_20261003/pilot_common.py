import json
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parent
VERIFY=ROOT.parent/'verification_efficiency_20261002'
RECOVERY=ROOT.parent/'task_neuron_recovery_20261001'
SOURCE=ROOT.parent/'task_neuron_specialization_20261001'
PRIOR=ROOT.parent/'sparse_draft_probe'
INFERENCE=ROOT.parents[1]/'LLM_mem/work/inference1'
sys.path.insert(0,str(VERIFY))
from common import save, MODEL

SEED=100201


def usage(now):
    total=0.
    for p in (ROOT/'runs').glob('*_status.json'):
        r=json.loads(p.read_text());total+=(r.get('ended',now)-r['started'])/3600
    return total


def earlier_usage():
    return sum(json.loads((RECOVERY/'budget.json').read_text())['gpu_hours'].values())+json.loads((VERIFY/'budget.json').read_text())['gpu_hours']


def norm(s):return ' '.join(s.split()).casefold()
