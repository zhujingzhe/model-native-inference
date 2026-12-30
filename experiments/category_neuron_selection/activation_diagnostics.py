"""Held-out activation energy retention, an observation not an accuracy metric."""
import json
import numpy as np
import torch
from common import ROOT, CATEGORIES, save
from evaluate_masks import actions_for


def retained(values,channels):
    # Equal layer weight over only the 30 actually pruned layers.
    return float(torch.stack([values[i,channels[i]].sum()/values[i].sum().clamp_min(1e-12) for i in range(30)]).mean())


def main():
    torch.set_num_threads(4)
    source=ROOT/'activations/validation';complete=json.loads((source/'complete.json').read_text())
    plans=torch.load(ROOT/'masks/plans.pt',map_location='cpu',weights_only=True)
    norms=torch.load(ROOT/'activations/train/down_column_norms.pt',map_location='cpu',weights_only=True)
    records=[]
    for i,info in enumerate(complete['records']):
        row=torch.load(source/f'{i:03d}.pt',map_location='cpu',weights_only=True)
        assert row['id']==info['id']
        for width in (50,75,87.5):
            actions=actions_for(row['category'],width)
            metrics={}
            for name,action in actions.items():
                channels=plans[action]['channels']
                metrics[name]=dict(activation=retained(row['decode_mean'],channels),
                    weighted=retained(row['decode_mean']*norms,channels),
                    prefill=retained(row['prefill_mean'],channels))
            records.append(dict(id=row['id'],category=row['category'],width=width,metrics=metrics))
    summary={}
    for width in (50,75,87.5):
        summary[str(width)]={}
        for category in ('all',*CATEGORIES):
            rows=[r for r in records if r['width']==width and (category=='all' or r['category']==category)]
            stats={}
            for key in ('activation','weighted','prefill'):
                delta=np.array([r['metrics']['category'][key]-r['metrics']['global'][key] for r in rows])
                strata=[[i for i,r in enumerate(rows) if r['category']==c] for c in CATEGORIES]
                rng=np.random.default_rng(100149)
                indices=np.concatenate([rng.choice(s,(2000,len(s)),replace=True) for s in strata if s],1)
                stats[key]=dict(means={m:float(np.mean([r['metrics'][m][key] for r in rows])) for m in rows[0]['metrics']},
                    category_minus_global=float(delta.mean()),paired_difference_ci95=np.quantile(delta[indices].mean(1),[.025,.975]).tolist(),
                    category_better_prompts=int((delta>0).sum()),n=len(rows))
            summary[str(width)][category]=stats
    save(ROOT/'results/activation_diagnostics.json',dict(summary=summary,records=records,
        masks_frozen_before_collection=True,source='48 development prompts, native BF16 greedy, max128/EOS; no mask updates',
        limitations='Activation energy and column-norm proxies are not final-answer quality, causal importance, or speedup. Generated trajectories may truncate at128.'))
    for width,domains in summary.items():print(width,domains['all']['activation'])


if __name__=='__main__':main()
