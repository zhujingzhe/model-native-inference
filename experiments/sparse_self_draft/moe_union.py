"""Untimed expert-dispatch counts on the predeclared validation subset."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from probe import DATASETS, Probe, dump


@torch.inference_mode()
def run(root):
    meta = json.loads((root/'metadata.json').read_text())
    frozen = json.loads((root/'frozen_policy.json').read_text())
    data = json.loads((root/'dataset.json').read_text())
    torch.set_num_threads(4)
    h = Probe(meta['model'])
    assert h.moe
    capture, calls = False, []
    for li, layer in enumerate(h.body.layers):
        def hook(module,args,output,li=li):
            if capture:
                full = h.action == 'full' or h.action == li//(h.n//6)
                active = 8 if full else int(8*h.rate)
                calls.append((li,output[2][:,:active].detach()))
        layer.mlp.gate.register_forward_hook(hook)
    rows = []
    for dataset in DATASETS:
        prompt = next(r for r in data['validation'] if r['dataset']==dataset)
        trace = h.teacher(h.ids(prompt['prompt']),meta['max_new_tokens'])
        a, k = meta['anchors'][0], meta['draft_tokens']
        if len(trace['tokens']) < a+k:
            continue
        for action in ('full','base',frozen['static_action']):
            calls, capture = [], True
            h.rollout(trace,a,action,frozen['rate'],k)
            capture = False
            q = [int(torch.unique(selected).numel()) for _,selected in calls if selected.shape[0]==1]
            v = [int(torch.unique(selected).numel()) for _,selected in calls if selected.shape[0]==k]
            assert len(q)==h.n*k and len(v)==h.n
            row = dict(dataset=dataset,action=action,draft_expert_calls=sum(q),verify_expert_calls=sum(v),
                       mean_verify_union_per_layer=float(np.mean(v)),min_verify_union=min(v),max_verify_union=max(v),
                       serial_native_expert_calls=h.n*k*8)
            rows.append(row)
            print(json.dumps(row),flush=True)
    dump(root/'expert_union_diagnostic.json',dict(rows=rows,
         note='Validation-only untimed measurement. Each expert call in the eager backend entails multiple kernels; counts are not latency by themselves.'))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('directory',type=Path)
    run(parser.parse_args().directory)
