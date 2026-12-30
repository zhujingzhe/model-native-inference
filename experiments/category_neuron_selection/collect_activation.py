"""Native BF16 calibration, preserving one independent mean per prompt."""
import argparse
import json
import time
import torch
from common import ROOT, MODEL, save
from probe import Probe


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser();p.add_argument('--split',choices=['train','validation'],default='train')
    p.add_argument('--max-tokens',type=int,default=128);a=p.parse_args()
    rows=json.loads((ROOT/'data/development.json').read_text())[a.split]
    out=ROOT/'activations'/a.split;out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(4);torch.manual_seed(1001)
    h=Probe(MODEL)
    for handle in h.handles:handle.remove()
    h.handles=[];h.action='full';h.capture=False
    n,width=h.n,h.config.intermediate_size
    totals=torch.zeros(n,width,device='cuda',dtype=torch.float32)
    prompt_mean=torch.zeros_like(totals)
    phase=['prefill']
    for li,layer in enumerate(h.body.layers):
        def hook(module,args,_li=li):
            value=args[0].reshape(-1,width).float().abs()
            if phase[0]=='prefill':prompt_mean[_li].copy_(value.mean(0))
            # Last prompt position predicts first generated token; count it once.
            totals[_li].add_(value[-1])
        h.handles.append(layer.mlp.down_proj.register_forward_pre_hook(hook))
    norms=torch.stack([l.mlp.down_proj.weight.float().norm(dim=0).cpu() for l in h.body.layers])
    torch.save(norms,out/'down_column_norms.pt')
    eos=h.model.generation_config.eos_token_id;eos=set(eos if isinstance(eos,list) else [eos])
    manifest=[]
    for i,row in enumerate(rows):
        dest=out/f'{i:03d}.pt'
        if dest.exists():
            old=torch.load(dest,map_location='cpu',weights_only=True)
            assert old['id']==row['id'] and old['max_tokens']==a.max_tokens
            manifest.append({k:old[k] for k in ('id','category','tokens','eos','max_tokens')})
            print('RESUME',a.split,i+1,flush=True);continue
        started=time.perf_counter();totals.zero_();prompt_mean.zero_();phase[0]='prefill'
        ids=torch.tensor([row['input_ids']],device='cuda')
        out_model=h.body(input_ids=ids,past_key_values=None,use_cache=True)
        cache=out_model.past_key_values
        token=h.model.lm_head(out_model.last_hidden_state[:,-1:]).argmax(-1)
        generated=[int(token.item())];phase[0]='decode'
        while len(generated)<a.max_tokens and generated[-1] not in eos:
            logits,_,cache=h.step(token,cache)
            token=logits[:,-1].argmax(-1,keepdim=True);generated.append(int(token.item()))
        record=dict(id=row['id'],category=row['category'],tokens=generated,
                    eos=generated[-1] in eos,max_tokens=a.max_tokens,
                    decode_mean=(totals/len(generated)).cpu(),prefill_mean=prompt_mean.cpu().clone())
        assert torch.isfinite(record['decode_mean']).all()
        torch.save(record,dest)
        manifest.append({k:record[k] for k in ('id','category','tokens','eos','max_tokens')})
        save(out/'progress.json',dict(completed=len(manifest),total=len(rows),records=manifest))
        print('COLLECT',a.split,i+1,len(rows),row['category'],len(generated),round(time.perf_counter()-started,2),flush=True)
        del cache,out_model
    save(out/'complete.json',dict(model=MODEL,split=a.split,max_tokens=a.max_tokens,
        reduction='prompt-equal; decode includes the final prefill position predicting token 1',records=manifest))


if __name__=='__main__':main()
