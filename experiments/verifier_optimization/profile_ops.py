"""Record existing CUDA kernel choices to explain shape-dependent results."""
import argparse
import json
from pathlib import Path
import torch
from safetensors import safe_open
from common import ROOT, MODEL, save
from projections import project


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);a=p.parse_args()
    out=ROOT/'results'/a.out;out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(4);torch.manual_seed(100221)
    model=Path(MODEL);index=json.loads((model/'model.safetensors.index.json').read_text())['weight_map']
    rows=[]
    for name in ('model.layers.0.self_attn.k_proj.weight','model.layers.0.mlp.gate_proj.weight','model.layers.0.self_attn.q_proj.weight'):
        with safe_open(model/index[name],framework='pt',device='cuda') as f:w=f.get_tensor(name)
        for q,style in ((1,'native'),(5,'native'),(5,'bmm_row'),(5,'bmm_col')):
            x=torch.randn(1,q,w.shape[1],device='cuda',dtype=w.dtype)
            for _ in range(3):project(x,w,style)
            torch.cuda.synchronize()
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as prof:
                project(x,w,style);torch.cuda.synchronize()
            events=[dict(name=e.name,device=str(e.device_type),time_us=e.device_time_total) for e in prof.events() if str(e.device_type)!='DeviceType.CPU']
            rows.append(dict(weight=name,q=q,style=style,events=events))
            print('KERNEL',name,q,style,events,flush=True)
    save(out/'kernels.json',rows)


if __name__=='__main__':main()
