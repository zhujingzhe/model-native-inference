"""New strong full-W8 control: independent repeat, K, and ngram interaction."""
import argparse
import json
from pathlib import Path
import shutil
import time

import torch

from neuron_mask_explore import install_channels
from probe import DATASETS,dump
from roadmap_long_common import CAMPAIGN,CampaignRunner,evaluate,metadata,setup_dense,summarize
from roadmap_r02 import plan
from runtime_followup import accept_with_bonus


class AdaptiveRunner(CampaignRunner):
    @torch.inference_mode()
    def generate(self,ids,n=64,action='full',k=0,adaptive=False,**kwargs):
        if not adaptive:return super().generate(ids,n,action,k,**kwargs)
        torch.cuda.synchronize();began=time.perf_counter();self.prefill(ids);torch.cuda.synchronize()
        p_ms=(time.perf_counter()-began)*1000;began=time.perf_counter();generated=self.token[0].tolist()
        rounds=accepted_total=bonus=rejected=tail=0;hist=[0]*(max(self.ks)+1);khist={};next_k=k
        while len(generated)<n:
            prefix=ids.shape[1]+len(generated)-1;self.start.fill_(prefix);actual_k=next_k
            if n-len(generated)<actual_k+1:
                self.replay('full',1);generated.append(int(self.token.item()));tail+=1;continue
            self.inputs[actual_k+1][:,:1].copy_(self.token)
            for j in range(actual_k):self.replay(action,1);self.drafts[:,j:j+1].copy_(self.token)
            self.inputs[actual_k+1][:,1:].copy_(self.drafts[:,:actual_k]);self.start.fill_(prefix)
            target=self.replay('full',actual_k+1)
            proposed,verified=torch.stack([self.inputs[actual_k+1][0],target[0]]).tolist()
            new,accepted=accept_with_bonus(proposed[1:],verified);generated.extend(new);self.token.fill_(new[-1])
            rounds+=1;accepted_total+=accepted;hist[accepted]+=1;bonus+=accepted==actual_k;rejected+=accepted<actual_k
            khist[actual_k]=khist.get(actual_k,0)+1;next_k=k if accepted==actual_k else 1
        torch.cuda.synchronize();d_ms=(time.perf_counter()-began)*1000
        assert len(generated)==n and accepted_total+rounds+tail==n-1
        return dict(tokens=generated,prefill_ms=p_ms,decode_ms=d_ms,d_tokens=n-1,rounds=rounds,accepted=accepted_total,
            rejected=rejected,bonus=bonus,tail=tail,accept_histogram=hist,ngram_lookups=0,ngram_hits=0,stages=[],variable_k=True,k_histogram=khist)


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--frozen',type=Path);args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=False);started=time.monotonic()
    for f in (__file__,'roadmap_long_common.py'):shutil.copy2(f,args.out/Path(f).name)
    dump(args.out/'design.json',dict(reason='Static R06 control full W8 unexpectedly beats R02 by2.516% on32 development prompts; acceptance nearly1. This independent run must validate it and reset strong controls.',
        r06='Independent process repeat of full W8 K2 vs w75/R02',
        r12='Full W8 fixed K1/2/3/4/8, choose on8 development prompts then freeze; K8 legal current q<=9 attention. One cheap rule: bestK after fully accepted previous block, otherwiseK1; AR tail.',
        r30='2x2 w75/fullW8 × ngram off/on atK2, plus fixed selected bestK and hybrid at identical bestK. Measure interaction; never multiply speedups.',
        gates='FullW8 K2 repeat vsR02; selected bestK vsfullW8 K2; hybrid_best vsfullW8 bestK. Each >=2% D reduction with CI>1. Final128 still unopened.',
        controls='full AR, w75, R02 and full W8; predeclared8-prompt selection and32-prompt3-repeat assessment; repeats are development not final test'))
    h,sizes=setup_dense();cfg=plan('w100',[12288]*5,torch.ones(36,12288));sizes['packed_ffn_bytes']['w100']=install_channels(h,cfg)
    runner=AdaptiveRunner(h,.75,5,[1,2,3,4,8]);runner.capture('w75',1);runner.capture('r02',1);runner.capture('w100',1)
    methods=dict(ar={},uniform75=dict(action='w75',k=2),r02=dict(action='r02',k=2),full2=dict(action='w100',k=2),
                 hybrid75=dict(action='w75',k=2,proposal='hybrid'),hybrid2=dict(action='w100',k=2,proposal='hybrid'))
    data=json.loads((CAMPAIGN/'dataset.json').read_text())
    check_ids=h.ids(data['validation'][0]['prompt'])
    fixed=runner.generate(check_ids,n=16,action='w100',k=1)
    adaptive=runner.generate(check_ids,n=16,action='w100',k=1,adaptive=True)
    checks={key:fixed[key]==adaptive[key] for key in ('tokens','rounds','accepted','rejected','bonus','tail')}
    assert all(checks.values()),checks
    dump(args.out/'adaptive_checks.json',checks)
    if args.frozen:policy=json.loads((args.frozen/'policy.json').read_text())
    else:
        screen_methods=dict(methods,**{f'full{k}':dict(action='w100',k=k) for k in (1,3,4,8)})
        scout=[r for d in DATASETS for r in [r for r in data['validation'] if r['dataset']==d][:2]]
        screen=evaluate(h,runner,scout,screen_methods,args.out,'screen',1)
        name=max([f'full{k}' for k in (1,2,3,4,8)],key=lambda n:screen[n]['vs_uniform75']['speedup'])
        policy=dict(best_k=int(name[4:]),frozen_at=time.time(),test_opened=False,selection='8 development prompts by totalD')
    dump(args.out/'policy.json',policy);best=policy['best_k']
    methods.update(full_best=dict(action='w100',k=best),hybrid_best=dict(action='w100',k=best,proposal='hybrid'),adaptive=dict(action='w100',k=best,adaptive=True))
    if best==2:
        methods.pop('full_best');methods.pop('hybrid_best');policy.update(full_best_name='full2',hybrid_best_name='hybrid2')
    else:policy.update(full_best_name='full_best',hybrid_best_name='hybrid_best')
    if args.frozen:
        prior=json.loads((args.frozen/'completion.json').read_text())['passed']
        names={'ar','uniform75','r02','full2',policy['full_best_name']}
        if prior['hybrid_vs_best']:names.add(policy['hybrid_best_name'])
        if prior['adaptive_vs_best']:names.add('adaptive')
        methods={name:value for name,value in methods.items() if name in names}
    dump(args.out/'policy.json',policy);dump(args.out/'methods.json',methods);dump(args.out/'metadata.json',dict(metadata(),**sizes))
    summary=evaluate(h,runner,data['validation'],methods,args.out)
    records=[json.loads(x) for x in (args.out/'validation.jsonl').read_text().splitlines()]
    matched={ref:summarize(records,methods,baseline=ref) for ref in {'full2',policy['full_best_name']}}
    dump(args.out/'matched_comparisons.json',matched)
    comparisons=dict(full2_vs_r02=summary['full2']['vs_r02'],bestK_vs_full2=matched['full2'][policy['full_best_name']]['vs_full2'])
    for key,name in [('hybrid_vs_best',policy['hybrid_best_name']),('adaptive_vs_best','adaptive')]:
        if name in methods:comparisons[key]=matched[policy['full_best_name']][name]['vs_'+policy['full_best_name']]
    dump(args.out/'completion.json',dict(status='complete',seconds=time.monotonic()-started,comparisons=comparisons,
        passed={k:v['latency_reduction']>=.02 and v['speedup_ci95'][0]>1 for k,v in comparisons.items()}))


if __name__=='__main__':main()
