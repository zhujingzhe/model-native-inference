"""Training-only category/global/matched-control masks, genuinely narrower FFNs."""
import json
import torch
from common import ROOT, CATEGORIES, save
from neuron_mask_explore import rank_channels

WIDTHS=(50,75,87.5)


def layer_normalize(scores):return scores/scores.mean(-1,keepdim=True).clamp_min(1e-12)


def counts_for(width):
    n=int(12288*width/100);assert n%128==0
    return [n]*30+[12288]*6


def overlap(a,b):
    return sum(len(set(x.tolist()) & set(y.tolist()))/len(x) for x,y in zip(a[:30],b[:30]))/30


def main():
    torch.set_num_threads(4)
    source=ROOT/'activations/train'
    complete=json.loads((source/'complete.json').read_text())
    rows=[torch.load(source/f'{i:03d}.pt',map_location='cpu',weights_only=True) for i in range(len(complete['records']))]
    assert len(rows)==96 and all(sum(r['category']==c for r in rows)==16 for c in CATEGORIES)
    values=torch.stack([r['decode_mean'] for r in rows]);global_mean=values.mean(0)
    means={c:values[[i for i,r in enumerate(rows) if r['category']==c]].mean(0) for c in CATEGORIES}
    shuffled=torch.randperm(len(rows),generator=torch.Generator().manual_seed(100132))
    random_scores=torch.rand(36,12288,generator=torch.Generator().manual_seed(100133))
    scores={'global':global_mean,'random':random_scores}
    for j,c in enumerate(CATEGORIES):
        scores['category:'+c]=means[c]
        scores['blend:'+c]=.5*layer_normalize(global_mean)+.5*layer_normalize(means[c])
        scores['shuffle:'+c]=values[shuffled[16*j:16*(j+1)]].mean(0)
    plans={};diagnostics={}
    for width in WIDTHS:
        counts=counts_for(width)
        for key,value in scores.items():
            name=f'{width:g}:{key}'
            plans[name]=dict(name=name,counts=counts,channels=rank_channels(value,counts),method=key,width=width)
        diagnostics[str(width)]={}
        for c in CATEGORIES:
            subset=[r['decode_mean'] for r in rows if r['category']==c]
            half=[rank_channels(torch.stack(subset[lo:lo+8]).mean(0),counts) for lo in (0,8)]
            own=plans[f'{width:g}:category:{c}']['channels']
            diagnostics[str(width)][c]=dict(category_vs_global_overlap=overlap(own,plans[f'{width:g}:global']['channels']),
                within_category_half_overlap=overlap(*half),
                vs_other_categories={d:overlap(own,plans[f'{width:g}:category:{d}']['channels']) for d in CATEGORIES if d!=c})
    plans['100:fullw8']=dict(name='100:fullw8',counts=[12288]*36,
        channels=[torch.arange(12288) for _ in range(36)],method='fullw8',width=100)
    dest=ROOT/'masks';dest.mkdir(exist_ok=False)
    torch.save(plans,dest/'plans.pt')
    torch.save(dict(scores=scores,column_norms=torch.load(source/'down_column_norms.pt',weights_only=True)),dest/'scores.pt')
    save(dest/'diagnostics.json',diagnostics)
    save(dest/'definition.json',dict(training_ids=[r['id'] for r in rows],widths=WIDTHS,
        reduction='mean per prompt, then mean per category; final six layers full width',
        primary_score='mean abs down_proj input; no causal-importance claim',
        wrong_mapping={c:CATEGORIES[(i+1)%len(CATEGORIES)] for i,c in enumerate(CATEGORIES)},
        shuffle_indices=shuffled.tolist(),random_seed=100133,
        weighted_proxy='available by multiplying scores and down_column_norms; NOT an additional selected candidate'))
    print(json.dumps(diagnostics,indent=2))


if __name__=='__main__':main()
