import json
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parent
VERIFY=ROOT.parent/'验证器优化'
RECOVERY=ROOT.parent/'推测验证正确性'
SOURCE=ROOT.parent/'类别神经元选择'
PRIOR=ROOT.parent/'稀疏自推测'
INFERENCE=ROOT.parents[1]/'experiments/双卡推理流水线'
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
