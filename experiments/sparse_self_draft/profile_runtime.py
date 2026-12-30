"""Untimed kernel attribution; not a CUDA-graph wall-latency benchmark."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import torch

from expert_kernels import register
from probe import Probe, dump
from runtime_followup import GraphRunner, load_dense_masks
from runtime_kernels import install_norms


@torch.inference_mode()
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--model',required=True)
    parser.add_argument('--previous',type=Path,required=True)
    parser.add_argument('--dataset',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    torch.set_num_threads(4)
    h=Probe(args.model)
    if h.moe:
        register();h.config._experts_implementation='local_fused'
    install_norms(h)
    frozen=json.loads((args.previous/'frozen_policy.json').read_text())
    load_dense_masks(h,args.previous,frozen['rate'])
    runner=GraphRunner(h,frozen['rate'],frozen['static_action'],[2])
    prompt=json.loads(args.dataset.read_text())['validation'][0]['prompt']
    ids=h.ids(prompt)
    result={}
    for action in ('full','base'):
        runner.prefill(ids)
        torch.cuda.synchronize()
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as prof:
            for _ in range(8):
                runner.forward(action,1)
            torch.cuda.synchronize()
        kernels=defaultdict(lambda:dict(us=0.,count=0))
        for event in prof.events():
            if str(event.device_type).endswith('CUDA'):
                kernels[event.name]['us']+=event.device_time_total
                kernels[event.name]['count']+=1
        rows=[dict(name=k,ms_per_step=v['us']/8000,count_per_step=v['count']/8) for k,v in kernels.items()]
        rows.sort(key=lambda r:r['ms_per_step'],reverse=True)
        result[action]=rows
        print(action,json.dumps(rows[:20],indent=2),flush=True)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    dump(args.out,result)


if __name__=='__main__':
    main()
