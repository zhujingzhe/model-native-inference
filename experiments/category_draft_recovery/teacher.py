"""Canonical original q1 trajectories, full teacher KV, logits; no draft runs."""
import argparse
import json
import time
import torch
from pilot_common import ROOT, save
from recovery_runtime import setup


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',default='teacher');a=p.parse_args()
    out=ROOT/a.out;out.mkdir(exist_ok=False)
    data=json.loads((ROOT/'data/dataset.json').read_text())
    h,runner,_=setup(max_cache=1024)
    eos=h.model.generation_config.eos_token_id;eos=set(eos if isinstance(eos,list) else [eos])
    records=[];started=time.time()
    for split in ('train','validation'):
        for row in data[split]:
            ids=torch.tensor([row['input_ids']],device='cuda');runner.prefill(ids)
            tokens=[int(runner.token.item())];logits=[]
            while len(tokens)<129 and tokens[-1] not in eos:
                runner.replay('full',1)
                logits.append(runner.logits['full',1][0,0].cpu())
                tokens.append(int(runner.token.item()))
            assert len(logits)>=4,(row['id'],len(logits))
            end=len(row['input_ids'])+len(tokens)-1
            kv=[(layer.keys[:,:,:end].cpu(),layer.values[:,:,:end].cpu()) for layer in runner.cache.layers]
            artifact=dict(id=row['id'],split=split,category=row['category'],input_ids=row['input_ids'],
                          tokens=tokens,logits=torch.stack(logits),kv=kv,
                          prefix_base=len(row['input_ids']),window_length=4,eos=tokens[-1] in eos,
                          reference='original BF16 q1 optimized AR; original prefill; no draft')
            name=row['id'].replace(':','_')+'.pt';torch.save(artifact,out/name)
            records.append(dict(id=row['id'],split=split,category=row['category'],path=name,
                                windows=len(logits)-3,generated_tokens=len(tokens),prefix_tokens=end))
            if len(records)%8==0:print('TEACHER',len(records),320,'seconds',round(time.time()-started,1),flush=True)
            save(out/'index.json',records)
    save(out/'completion.json',dict(records=len(records),canonical_q1=True,torch=torch.__version__,gpu=torch.cuda.get_device_name(),seconds=time.time()-started))


if __name__=='__main__':main()
