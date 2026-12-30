"""Cheap screening; random hidden states are not end-to-end correctness evidence."""
import argparse
import json
from pathlib import Path
import statistics
import torch
from safetensors import safe_open
from common import ROOT, MODEL, save
from projections import project, compare, bench


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(); p.add_argument('--out', required=True)
    p.add_argument('--streams', action='store_true'); a = p.parse_args()
    out = ROOT/'results'/a.out; out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4); torch.manual_seed(100202)
    model = Path(MODEL)
    index = json.loads((model/'model.safetensors.index.json').read_text())['weight_map']
    names = ['model.layers.0.self_attn.'+s+'.weight' for s in ('q_proj', 'k_proj', 'v_proj', 'o_proj')]
    names += ['model.layers.0.mlp.'+s+'.weight' for s in ('gate_proj', 'up_proj', 'down_proj')]
    names += ['lm_head.weight']
    styles = ['native', 'row', 'bmm_row', 'bmm_col', 'mm_transposed']
    if a.streams: styles = ['native','row','stream_rows']
    save(out/'design.json', dict(torch=torch.__version__, cuda=torch.version.cuda,
         gpu=torch.cuda.get_device_name(), weights=names, qs=[5,9], seeds=[100202,100203,100204],
         styles=styles, scope='real weights, random hidden, no model correctness or speedup claim'))
    rows = []
    for name in names:
        with safe_open(model/index[name], framework='pt', device='cuda') as reader:
            w = reader.get_tensor(name)
        for q in (5,9):
            for seed in (100202,100203,100204):
                torch.manual_seed(seed)
                x = torch.randn(1,q,w.shape[1], device='cuda', dtype=torch.bfloat16)
                ref = project(x,w,'row')
                for style in styles:
                    y = project(x,w,style)
                    row = dict(weight=name, shape=list(w.shape), q=q, seed=seed, style=style,
                               **compare(y,ref))
                    if seed == 100202:
                        row['graph_ms_trials'] = [bench(lambda: project(x,w,style)) for _ in range(3)]
                        row['graph_ms'] = statistics.median(row['graph_ms_trials'])
                    rows.append(row)
            print('MICRO', name, q, {s: all(r['exact'] for r in rows if r['weight']==name and r['q']==q and r['style']==s) for s in styles}, flush=True)
            save(out/'records.json', rows)
        del w
    summary = {s: dict(exact=sum(r['exact'] for r in rows if r['style']==s),
                       comparisons=sum(r['style']==s for r in rows)) for s in styles}
    save(out/'summary.json', summary); print('SUMMARY', json.dumps(summary), flush=True)


if __name__ == '__main__': main()
