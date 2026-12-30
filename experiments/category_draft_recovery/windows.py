"""Compare deployed W8 to BF16 training on identical four-step development windows."""
import json
import torch
from pilot_common import ROOT,save
from evaluate import setup
from student import kl_loss


@torch.inference_mode()
def main():
    out=ROOT/'results/windows';out.mkdir(parents=True,exist_ok=False)
    h,runner,data=setup(out,1024)
    index=json.loads((ROOT/'teacher/index.json').read_text())
    rows=[r for r in index if r['split']=='validation'];records=[]
    for i,row in enumerate(rows):
        record=torch.load(ROOT/'teacher'/row['path'],map_location='cpu',weights_only=True)
        domain=row['category']
        methods={'ar':'full','fullw8':'100:fullw8',
            'untrained_global':'75:global','untrained_category':f'75:category:{domain}',
            'trained_global':f'trained:{domain}:global','trained_category':f'trained:{domain}:category'}
        for anchor in (0,(row['windows']-1)//2):
            length=record['prefix_base']+anchor;outputs={}
            for name,action in methods.items():
                for layer,(k,v) in zip(runner.cache.layers,record['kv']):
                    layer.keys[:,:,:length].copy_(k[:,:,:length]);layer.values[:,:,:length].copy_(v[:,:,:length])
                runner.start.fill_(length);logits=[]
                for j in range(4):
                    runner.token.fill_(record['tokens'][anchor+j]);runner.replay(action,1)
                    logits.append(runner.logits[action,1][0,0].clone())
                draft=torch.stack(logits);teacher=record['logits'][anchor:anchor+4].cuda()
                outputs[name]=dict(kl=float(kl_loss(draft,teacher)),
                    top1=float((draft.argmax(-1)==teacher.argmax(-1)).float().mean()),
                    max_abs=float((draft.float()-teacher.float()).abs().max()))
            assert outputs['ar']['top1']==1. and outputs['ar']['max_abs']==0.,(row['id'],anchor,outputs['ar'])
            records.append(dict(id=row['id'],category=domain,anchor=anchor,outputs=outputs))
        print('WINDOWS',i+1,len(rows),flush=True)
    save(out/'records.json',records)
    summary={}
    for domain in ('math','code'):
        selected=[r for r in records if r['category']==domain]
        summary[domain]={name:{metric:sum(r['outputs'][name][metric] for r in selected)/len(selected)
            for metric in ('kl','top1')} for name in methods}
    save(out/'summary.json',summary)
    save(out/'completion.json',dict(prompts=len(rows),windows=len(records),canonical_target_logits_bitwise=True))
    print('SUMMARY',summary,flush=True)


if __name__=='__main__':main()
