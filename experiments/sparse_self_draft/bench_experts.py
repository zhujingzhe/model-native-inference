"""Real checkpoint-layer numerical and CUDA-graph benchmark (not model speedup)."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

from safetensors import safe_open
import torch
from transformers.integrations.moe import batched_mm_experts_forward

from expert_kernels import execute_experts, fused_experts
from quant_draft import pack
from probe import dump
from runtime_followup import timer


@torch.inference_mode()
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--model',type=Path,default=Path('/data1/hf_models/Qwen3-30B-A3B-Instruct-2507'))
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--quant-draft',action='store_true')
    args=parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(48021)
    root=args.model
    index=json.loads((root/'model.safetensors.index.json').read_text())['weight_map']
    def weight(key):
        with safe_open(root/index[key],framework='pt',device='cuda') as reader:
            return reader.get_tensor(key)
    gu=[]; down=[]
    for e in range(128):
        prefix=f'model.layers.24.mlp.experts.{e}'
        gu.append(torch.cat([weight(prefix+'.gate_proj.weight'),weight(prefix+'.up_proj.weight')]))
        down.append(weight(prefix+'.down_proj.weight'))
    module=SimpleNamespace(num_experts=128,gate_up_proj=torch.stack(gu),down_proj=torch.stack(down),
        has_gate=True,has_bias=False,is_transposed=False,
        _apply_gate=lambda x:torch.nn.functional.silu(x.chunk(2,-1)[0])*x.chunk(2,-1)[1])
    del gu,down
    packed={bits:pack(module.gate_up_proj,module.down_proj,bits) for bits in (4,8)} if args.quant_draft else {}
    rows=[]
    for n in ((1,) if args.quant_draft else (1,3,5,9,16)):
        x=torch.randn(n,2048,device='cuda',dtype=torch.bfloat16)
        full_ids=torch.rand(n,128,device='cuda').topk(8,-1).indices
        full_weights=torch.rand(n,8,device='cuda').softmax(-1).bfloat16()
        for t in ((4,) if args.quant_draft else (4,8)):
            ids,r=full_ids[:,:t],full_weights[:,:t]
            ref=batched_mm_experts_forward(module,x,ids,r)
            fused=fused_experts(module,x,ids,r)
            error=float((ref.float()-fused.float()).norm()/ref.float().norm().clamp_min(1e-9))
            assert torch.isfinite(fused).all() and error<.025,(n,t,error)
            timings={}
            errors={}
            candidates=[('batched_mm',batched_mm_experts_forward),('local_fused',fused_experts)]
            candidates += [(f'w{bits}',lambda m,x,ids,r,bits=bits:execute_experts(x,ids,r,**packed[bits])) for bits in packed]
            for name,fn in candidates:
                value=fn(module,x,ids,r)
                errors[name]=float((ref.float()-value.float()).norm()/ref.float().norm())
                stream=torch.cuda.Stream(); stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    for _ in range(3):
                        fn(module,x,ids,r)
                torch.cuda.current_stream().wait_stream(stream)
                graph=torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    output=fn(module,x,ids,r)
                timings[name]=timer(graph.replay,30)
                del graph,output
            row=dict(tokens=n,topk=t,relative_l2_error=error,max_abs_error=float((ref-fused).abs().max()),
                ms=timings,errors=errors,speedup=timings['batched_mm']/timings['local_fused'])
            rows.append(row);print(json.dumps(row),flush=True)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    dump(args.out,dict(rows=rows,torch=torch.__version__,gpu=torch.cuda.get_device_name(),
        note='One real checkpoint FFN, random activations/routing; kernel microbenchmark, not full decode speedup.'))


if __name__=='__main__':
    main()
