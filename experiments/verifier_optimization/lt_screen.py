"""Finite existing-cuBLASLt candidate screen preserving the original q1 reference."""
import argparse
import json
from pathlib import Path
import statistics
import torch
from safetensors import safe_open
from common import ROOT, MODEL, save
from projections import project, compare, bench
from lt_ops import Lt, serialize


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);a=p.parse_args()
    out=ROOT/'results'/a.out;out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(4);lt=Lt()
    model=Path(MODEL);index=json.loads((model/'model.safetensors.index.json').read_text())['weight_map']
    rows=[];chosen={}
    for name in ('model.layers.0.mlp.gate_proj.weight','model.layers.0.self_attn.k_proj.weight'):
        with safe_open(model/index[name],framework='pt',device='cuda') as f:w=f.get_tensor(name)
        algorithms={}
        for search_q in (1,5,9):
            for algo in lt.heuristics(search_q,*w.shape):algorithms[tuple(serialize(algo))]=algo
        print('ALGOS',name,len(algorithms),flush=True)
        for q in (5,9):
            refs=[];xs=[]
            for seed in (100231,100232,100233):
                torch.manual_seed(seed);x=torch.randn(1,q,w.shape[1],device='cuda',dtype=w.dtype)
                xs.append(x);refs.append(project(x,w,'row'))
            viable=[]
            for number,algo in enumerate(algorithms.values()):
                row=dict(weight=name,q=q,number=number,algo=serialize(algo))
                try:
                    row['comparisons']=[compare(lt.linear(x,w,algo),ref) for x,ref in zip(xs,refs)]
                    row['exact']=all(r['exact'] for r in row['comparisons'])
                    if row['exact']:
                        row['graph_ms_trials']=[bench(lambda:lt.linear(xs[0],w,algo)) for _ in range(3)]
                        row['graph_ms']=statistics.median(row['graph_ms_trials']);viable.append(row)
                except RuntimeError as exc:row['error']=str(exc)
                rows.append(row)
            if viable:
                best=min(viable,key=lambda r:r['graph_ms']);chosen[f'{w.shape[0]},{w.shape[1]},{q}']=best
            print('LT_SCREEN',name,q,'exact',len(viable),'best_ms',min([r['graph_ms'] for r in viable],default=None),flush=True)
            save(out/'records.json',rows);save(out/'chosen.json',chosen)
    save(out/'metadata.json',dict(library=lt.library,torch=torch.__version__,count_limit_per_shape=64,
         seeds=[100231,100232,100233],scope='random activation screen, old q1 reference unchanged',new_gpu_kernels=False))


if __name__=='__main__':main()
