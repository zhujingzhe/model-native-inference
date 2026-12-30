"""R10 native activation locality, with local contribution-error controls."""
import json
from pathlib import Path
import time

import numpy as np
from safetensors import safe_open
import torch

from probe import dump
from roadmap_long_common import CAMPAIGN


def main():
    torch.set_num_threads(2);began=time.monotonic()
    out=CAMPAIGN/'locality';out.mkdir(exist_ok=False)
    (out/Path(__file__).name).write_bytes(Path(__file__).read_bytes())
    root=CAMPAIGN/'calibration';traces=json.loads((root/'traces.json').read_text())
    fixed=torch.load(root/'scores.pt',map_location='cpu',weights_only=True)['scores']['uniform768']
    model=Path('/data1/hf_models/Qwen3-8B');index=json.loads((model/'model.safetensors.index.json').read_text())['weight_map']
    weights={}
    for layer in (6,18,29):
        key=f'model.layers.{layer}.mlp.down_proj.weight'
        with safe_open(model/index[key],framework='pt',device='cpu') as stream:weights[layer]=stream.get_tensor(key).float()
    rows=[]
    for i,trace in enumerate(traces):
        data=torch.load(root/trace['path'],map_location='cpu',weights_only=True)
        for layer in (6,18,29):
            a=data['activation'][:,layer].float();n=len(a)
            ids=a.abs().topk(9216,-1,sorted=False).indices
            masks=torch.zeros_like(a,dtype=torch.bool).scatter_(1,ids,True)
            global_mask=torch.zeros(12288,dtype=torch.bool);global_mask[fixed[layer].topk(9216).indices]=True
            subset=torch.linspace(0,n-1,min(8,n)).round().long();full=a[subset]@weights[layer].T
            denominator=float(full.square().sum())
            for period in (1,4,16,'prompt','global'):
                if period=='global':mask=global_mask.expand_as(masks)
                elif period=='prompt':mask=masks[:1].expand_as(masks)
                else:mask=masks[(torch.arange(n)//period)*period]
                overlap=(mask&masks).sum(1).float()/9216
                oracle_mass=(a.abs()*masks).sum(1)
                mass=(a.abs()*mask).sum(1)/oracle_mass.clamp_min(1e-12)
                removed=(a[subset]*(~mask[subset]))@weights[layer].T
                rows.append(dict(id=trace['id'],dataset=trace['dataset'],layer=layer,period=period,
                    mean_retained_set_overlap=float(overlap.mean()),
                    overlap_above_independent_random=(float(overlap.mean())-.75)/.25,
                    activation_mass_vs_current_oracle=float(mass.mean()),
                    relative_local_contribution_mse=float(removed.square().sum())/max(denominator,1e-12),
                    positions=n,error_positions=subset.tolist()))
        print('LOCALITY',i+1,len(traces),flush=True)
    summary={}
    for period in (1,4,16,'prompt','global'):
        rs=[r for r in rows if r['period']==period]
        summary[str(period)]={k:float(np.mean([r[k] for r in rs])) for k in
            ('mean_retained_set_overlap','overlap_above_independent_random','activation_mass_vs_current_oracle','relative_local_contribution_mse')}
    dump(out/'results.json',dict(rows=rows,summary=summary,seconds=time.monotonic()-began,
        scope='24 training prompts, three layers, native first128 window. Equal 75% width. Updating uses oracle current native activations and is not an available online selector.',
        error='FP32 removed-channel contribution sum divided by full FFN-output energy, sampled eight positions/prompt/layer. No W8 rounding or mixed draft state. No speed/acceptance claim.',
        random_overlap_reference=.75))
    print(json.dumps(summary),flush=True)


if __name__=='__main__':main()
