import types
import json
import torch
from common import ROOT, PREVIOUS
from recovery_runtime import setup
from projections import project
from lt_ops import Lt, deserialize

SENSITIVE = ('k_proj','v_proj','gate_proj','up_proj')


def install_selective(h, lt_path=None):
    if lt_path is not None:
        h.lt=Lt()
        h.lt_algos={k:deserialize(v['algo']) for k,v in json.loads(lt_path.read_text()).items()}
    for name, module in h.model.named_modules():
        if not isinstance(module, torch.nn.Linear): continue
        original = module.forward
        sensitive = name.split('.')[-1] in SENSITIVE
        gate_up = name.split('.')[-1] in ('gate_proj','up_proj')
        def forward(self, x, _original=original, _sensitive=sensitive, _gate_up=gate_up):
            if h.action=='full' and h.verify_q>1 and h.verify_style in ('selective','selective_streams','selective_lt'):
                assert self.bias is None
                if h.verify_style=='selective_lt' and _gate_up:
                    n,k=self.weight.shape;q=x.numel()//k
                    return h.lt.linear(x.contiguous(),self.weight,h.lt_algos[f'{n},{k},{q}'])
                style = ('stream_rows' if h.verify_style in ('selective_streams','selective_lt') else 'row') if _sensitive else 'native'
                return project(x,self.weight,style)
            return _original(x)
        module.forward = types.MethodType(forward,module)


def setup_selective(max_cache=1024, lt_path=None):
    h, runner, plans = setup(max_cache=max_cache)
    install_selective(h, lt_path=lt_path)
    return h, runner, plans
