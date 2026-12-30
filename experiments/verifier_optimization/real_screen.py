"""True q1 activations and fixed-prefix KV before promoting a selective verifier."""
import argparse
import json
import statistics
import torch
from common import ROOT, SOURCE, save
from selective_runtime import setup_selective
from phase_a import position_at, snapshot, restore
from projections import project, compare


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',required=True)
    p.add_argument('--streams',action='store_true');p.add_argument('--lt',action='store_true');a=p.parse_args()
    out=ROOT/'results'/a.out;out.mkdir(parents=True,exist_ok=False)
    h,runner,plans=setup_selective(lt_path=ROOT/'results/lt_screen/chosen.json' if a.lt else None)
    styles=['native','row_linears','selective']
    if a.streams:styles+=['selective_streams']
    if a.lt:styles+=['selective_lt']
    for style in styles[1:]:runner.capture_style(style)
    source=json.loads((SOURCE/'data/development.json').read_text())['validation']
    rows=[next(r for r in source if r['category']==c) for c in ('math','code')]
    records=[];linears=[]
    for row in rows:
        ids=torch.tensor([row['input_ids']],device='cuda');runner.select_style('native')
        ref=runner.generate(ids,n=64,action='full')['tokens']
        for anchor in (0,32):
            for q in (5,9):
                prefix=position_at(runner,ids,ref,anchor+1);base=snapshot(runner,prefix)
                tokens=ref[anchor:anchor+q];block=torch.tensor([tokens],device='cuda')
                activations={};outputs={};handles=[]
                def hook(name):
                    def call(m,args,y):
                        activations.setdefault(name,[]).append(args[0].clone())
                        outputs.setdefault(name,[]).append(y.clone())
                    return call
                modules={n:m for n,m in h.model.named_modules() if isinstance(m,torch.nn.Linear)}
                for name,m in modules.items():handles.append(m.register_forward_hook(hook(name)))
                logits=[]
                for token in tokens:
                    runner.token.fill_(token);runner.forward('full',1);logits.append(runner.last_logits.clone())
                for handle in handles:handle.remove()
                reference=torch.cat(logits,dim=1)
                kvref=[(l.keys[:,:,prefix:prefix+q].clone(),l.values[:,:,prefix:prefix+q].clone()) for l in runner.cache.layers]
                for name,xs in activations.items():
                    x=torch.cat(xs,dim=1);y=torch.cat(outputs[name],dim=1)
                    linears.append(dict(id=row['id'],anchor=anchor,q=q,module=name,
                                        **compare(project(x,modules[name].weight,'native'),y)))
                for style in styles:
                    restore(runner,base,prefix)
                    _,value=runner.verify(block,prefix,style)
                    kv_equal=all(torch.equal(l.keys[:,:,prefix:prefix+q],k) and torch.equal(l.values[:,:,prefix:prefix+q],v) for l,(k,v) in zip(runner.cache.layers,kvref))
                    old_equal=all(torch.equal(l.keys[:,:,:prefix],k) and torch.equal(l.values[:,:,:prefix],v) for l,(k,v) in zip(runner.cache.layers,base))
                    trials=[]
                    for t in range(9):
                        runner.start.fill_(prefix)
                        begin,end=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
                        begin.record();runner.replay('full',q);end.record();end.synchronize()
                        if t>=2:trials.append(begin.elapsed_time(end))
                    records.append(dict(id=row['id'],anchor=anchor,q=q,style=style,
                         kv_exact=kv_equal,history_immutable=old_equal,**compare(value,reference),
                         verify_ms=statistics.median(trials),trials=trials))
                save(out/'records.json',records);save(out/'linears.json',linears)
                print('REAL',row['id'],anchor,q,{s:records[-len(styles)+i]['exact'] for i,s in enumerate(styles)},flush=True)
    summary={s:dict(exact=sum(r['exact'] and r['kv_exact'] and r['history_immutable'] for r in records if r['style']==s),
                   cases=sum(r['style']==s for r in records),
                   q_ms={q:statistics.mean(r['verify_ms'] for r in records if r['style']==s and r['q']==q) for q in (5,9)}) for s in styles}
    save(out/'summary.json',summary);print('SUMMARY',json.dumps(summary),flush=True)


if __name__=='__main__':main()
