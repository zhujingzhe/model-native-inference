"""Development-only followup: K4 vs K8 for the promising math category."""
import json
import random
import torch
from common import ROOT, save
from experiment_runtime import setup, add_plan


@torch.inference_mode()
def main():
    out=ROOT/'results/math_k_development';out.mkdir(parents=True,exist_ok=False)
    choice=json.loads((ROOT/'development_choice.json').read_text());assert choice['variant']=='category'
    width=choice['width'];plans=torch.load(ROOT/'masks/plans.pt',weights_only=True)
    h,runner,meta=setup(plans)
    for name in (f'{width:g}:global',f'{width:g}:category:math'):add_plan(h,runner,plans[name])
    rows=[r for r in json.loads((ROOT/'data/development.json').read_text())['validation'] if r['category']=='math']
    methods={'fullw8_k8':('100:fullw8',8),'global_k4':(f'{width:g}:global',4),
        'category_k4':(f'{width:g}:category:math',4),'global_k8':(f'{width:g}:global',8),
        'category_k8':(f'{width:g}:category:math',8)}
    with (out/'records.jsonl').open('x') as stream:
        for i,row in enumerate(rows):
            ids=torch.tensor([row['input_ids']],device='cuda')
            for action,k in methods.values():runner.generate(ids,n=16,action=action,k=k)
            for repeat in range(2):
                order=list(methods);random.Random(100147+i+100*repeat).shuffle(order)
                outputs={name:runner.generate(ids,n=64,action=methods[name][0],k=methods[name][1]) for name in order}
                stream.write(json.dumps(dict(id=row['id'],category='math',repeat=repeat,outputs=outputs))+'\n');stream.flush()
            print('MATH K CHECK',i+1,len(rows),flush=True)
    save(out/'complete.json',dict(metadata=meta,records=2*len(rows),width=width,known_label_zero_cost=True,
        exploratory_amendment='Motivated by math development gain, before freeze/test; only K4/K8 at fixed width'))


if __name__=='__main__':main()
