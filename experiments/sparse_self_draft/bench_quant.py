"""Dense draft FFN BF16/W8/W4 kernel screen on a real masked checkpoint layer."""
import argparse
import json
from pathlib import Path

from safetensors import safe_open
import torch

from expert_kernels import execute_experts
from probe import dump
from quant_draft import pack
from runtime_followup import timer


@torch.inference_mode()
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    torch.set_num_threads(4);torch.manual_seed(22168)
    root=Path('/data1/hf_models/Qwen3-8B')
    index=json.loads((root/'model.safetensors.index.json').read_text())['weight_map']
    li=17
    def weight(name):
        key=f'model.layers.{li}.mlp.{name}.weight'
        with safe_open(root/index[key],framework='pt',device='cuda') as reader:
            return reader.get_tensor(key)
    gate,up,down=weight('gate_proj'),weight('up_proj'),weight('down_proj')
    masks=json.loads(Path('results/dense_main/masks.json').read_text())['keep_blocks']['0.75'][str(li)]
    kept=torch.tensor([b*256+c for b in masks for c in range(256)],device='cuda')
    x=torch.randn(1,gate.shape[1],device='cuda',dtype=torch.bfloat16)
    ids=torch.zeros((1,1),device='cuda',dtype=torch.long)
    weights=torch.ones((1,1),device='cuda',dtype=torch.bfloat16)
    def native(g,u,d):
        return torch.nn.functional.linear(torch.nn.functional.silu(torch.nn.functional.linear(x,g))*torch.nn.functional.linear(x,u),d)
    rows=[]
    for retention in (1.,.75):
        g,u,d=(gate,up,down) if retention==1. else (gate[kept].contiguous(),up[kept].contiguous(),down[:,kept].contiguous())
        wg=torch.cat([g,u],0)[None];wd=d[None]
        ref=native(g,u,d)
        options=[('native',lambda:native(g,u,d)),('fused_bf16',lambda:execute_experts(x,ids,weights,wg,wd))]
        packed={bits:pack(wg,wd,bits) for bits in (8,4)}
        for bits in (8,4):
            options.append((f'w{bits}',lambda bits=bits:execute_experts(x,ids,weights,**packed[bits])))
        for name,fn in options:
            output=fn()
            error=float((output.float()-ref.float()).norm()/ref.float().norm())
            stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):fn()
            torch.cuda.current_stream().wait_stream(stream)
            graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):result=fn()
            row=dict(retention=retention,implementation=name,relative_l2_error=error,ms=timer(graph.replay,30))
            rows.append(row);print(json.dumps(row),flush=True)
            del graph,result
    args.out.parent.mkdir(parents=True,exist_ok=True)
    dump(args.out,rows)


if __name__=='__main__':
    main()
