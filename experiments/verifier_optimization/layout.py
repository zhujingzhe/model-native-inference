"""Fixed finite shape-routing screen; no automatic numerical tolerance acceptance."""
import argparse
import json
from pathlib import Path
import statistics
import torch
import torch.nn.functional as F
from safetensors import safe_open
from common import ROOT, MODEL, save
from projections import project, compare, bench


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);a=p.parse_args()
    out=ROOT/'results'/a.out;out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(4)
    model=Path(MODEL);index=json.loads((model/'model.safetensors.index.json').read_text())['weight_map']
    names=['model.layers.0.self_attn.k_proj.weight','model.layers.0.mlp.gate_proj.weight']
    rows=[]
    for name in names:
        with safe_open(model/index[name],framework='pt',device='cuda') as reader:w=reader.get_tensor(name)
        padded_w=F.pad(w,(0,0,0,(4096-w.shape[0]%4096)%4096))
        if padded_w.shape==w.shape:padded_w=F.pad(w,(0,0,0,4096))
        for q in (5,9):
            for seed in (100211,100212,100213):
                torch.manual_seed(seed);x=torch.randn(1,q,w.shape[1],device='cuda',dtype=w.dtype)
                ref=project(x,w,'row')
                methods={s:(lambda s=s:project(x,w,s)) for s in ['native','row','chunk512','chunk1024','chunk2048','chunk4096','chunk8192','padq16','padq32','padq64']}
                methods['pad_output']=lambda:F.linear(x,padded_w)[...,:w.shape[0]]
                for style,fn in methods.items():
                    row=dict(weight=name,q=q,seed=seed,style=style,**compare(fn(),ref))
                    if seed==100211:row['graph_ms']=statistics.median(bench(fn) for _ in range(3))
                    rows.append(row)
            print('LAYOUT',name,q,{s:all(r['exact'] for r in rows if r['weight']==name and r['q']==q and r['style']==s) for s in methods},flush=True)
            save(out/'records.json',rows)
    save(out/'design.json',dict(weights=names,seeds=[100211,100212,100213],scope='random activations; finite existing-operation layout changes; padding weights prepared offline'))


if __name__=='__main__':main()
