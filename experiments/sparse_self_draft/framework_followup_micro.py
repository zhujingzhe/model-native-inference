"""Screen fixed W8 row tiles on one dense layer, before any closed-loop choice."""
import json
import os
from pathlib import Path
import random
import statistics

import torch
from safetensors import safe_open

from draft_head_probe import graph_time
from expert_kernels import execute_experts
from framework_followup_kernels import execute_dense
from quant_draft import pack


@torch.inference_mode()
def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='1'
    torch.set_num_threads(4);torch.manual_seed(20260930)
    out=Path('results/framework_followup_20260930/w8_micro.json');assert not out.exists()
    model=Path('/data1/hf_models/Qwen3-8B')
    index=json.loads((model/'model.safetensors.index.json').read_text())['weight_map']
    def weight(suffix):
        key='model.layers.0.mlp.'+suffix+'.weight'
        with safe_open(model/index[key],framework='pt',device='cuda') as f:return f.get_tensor(key)
    g,u,d=weight('gate_proj'),weight('up_proj'),weight('down_proj')
    packed=pack(torch.cat([g,u],0)[None].contiguous(),d[None].contiguous(),8)
    x=torch.randn((1,g.shape[1]),device='cuda',dtype=torch.bfloat16)
    ids=torch.zeros((1,1),device='cuda',dtype=torch.long);weights=torch.ones((1,1),device='cuda',dtype=torch.bfloat16)
    funcs={'original_bo4':lambda:execute_experts(x,ids,weights,**packed)}
    funcs.update({f'dense_bo{bo}':lambda bo=bo:execute_dense(x,ids,weights,**packed,bo=bo) for bo in (1,2,4,8,16)})
    rows={k:dict(trials_ms=[],bitwise_equal=0,max_abs=0.) for k in funcs}
    for _ in range(12):
        x.normal_();ref=funcs['original_bo4']()
        for name,fn in funcs.items():
            y=fn();rows[name]['bitwise_equal']+=int(torch.equal(ref,y))
            rows[name]['max_abs']=max(rows[name]['max_abs'],float((ref.float()-y.float()).abs().max()))
    for repeat in range(5):
        order=list(funcs);random.Random(930+repeat).shuffle(order)
        for name in order:rows[name]['trials_ms'].append(graph_time(funcs[name],100))
    for row in rows.values():row['median_ms']=statistics.median(row['trials_ms'])
    value=dict(scope='one layer, random hidden states, fixed W8 weights; not end-to-end speedup',
        tested_vectors=12,shape=dict(h=x.shape[-1],i=g.shape[0]),results=rows)
    out.write_text(json.dumps(value,indent=2)+'\n');print(json.dumps(value,indent=2))


if __name__=='__main__':main()
