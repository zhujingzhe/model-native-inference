"""Small shared helpers for the authorized full-roadmap campaign."""
from collections import defaultdict
import json
import os
from pathlib import Path
import random
import subprocess
import time

import numpy as np
import torch

from decode_attention import install_attention
from draft_head_probe import install_draft_head
from neuron_mask_explore import install_channels
from probe import Probe,dump
from roadmap_r02 import plan
from runtime_analyze import paired_summary
from runtime_followup import GraphRunner,accept_with_bonus
from runtime_kernels import install_norms


CAMPAIGN=Path('results/longrun_20260930')


def setup_dense(probe_cls=Probe):
    torch.set_num_threads(4);torch.manual_seed(93032)
    h=probe_cls('/data1/hf_models/Qwen3-8B')
    scores=torch.load('results/neuron_calibration/scores.pt',map_location='cpu',weights_only=True)['global_scores']['activation']
    p=plan('w75',[9216]*5,scores)
    prior=torch.load('results/r02_budget_20260930/chosen.pt',map_location='cpu',weights_only=True)
    sizes={'w75':install_channels(h,p),'r02':install_channels(h,dict(prior,name='r02'))}
    h.neuron_bank['base']=h.neuron_bank['w75'];h.neuron_bank[5]=h.neuron_bank['w75']
    install_norms(h);install_attention(h);head=install_draft_head(h)
    return h,dict(packed_ffn_bytes=sizes,head_bytes=head)


def ngram_candidates(history,k,max_n=4):
    """Most recent prior exact suffix with k observed continuation tokens."""
    for n in range(min(max_n,len(history)),1,-1):
        key=history[-n:]
        for start in range(len(history)-n-k,-1,-1):
            if history[start:start+n]==key:return history[start+n:start+n+k]
    return None


class CampaignRunner(GraphRunner):
    def capture_draft(self,action,k):
        if not hasattr(self,'draft_graphs'):self.draft_graphs={}
        def call():
            self.inputs[k+1][:,:1].copy_(self.token)
            for j in range(k):
                self.forward(action,1)
                self.drafts[:,j:j+1].copy_(self.token)
            self.inputs[k+1][:,1:].copy_(self.drafts[:,:k])
            self.start.sub_(k)
        stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):self.start.zero_();call()
        torch.cuda.current_stream().wait_stream(stream);torch.cuda.synchronize()
        self.start.zero_();graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):call()
        self.draft_graphs[action,k]=graph

    @torch.inference_mode()
    def generate(self,ids,n=64,action='full',k=0,fused=False,proposal=None,profile=False):
        assert ids.shape[1]+n+max(self.ks)+1<=self.max_cache and n<=self.history.shape[1]
        torch.cuda.synchronize();began=time.perf_counter();self.prefill(ids)
        prefix_ids=ids[0].tolist() if proposal else []
        self.history[:,:1].copy_(self.token)
        torch.cuda.synchronize();p_ms=(time.perf_counter()-began)*1000
        began=time.perf_counter();hist=[0]*(k+1);stages=[]
        rounds=accepted_total=bonus=rejected=tail=hits=lookups=0
        if action=='full' and proposal is None:
            for pos in range(1,n):
                self.replay('full',1);self.history[:,pos:pos+1].copy_(self.token)
            torch.cuda.synchronize();d_ms=(time.perf_counter()-began)*1000
            generated=self.history[0,:n].tolist()
        else:
            generated=self.token[0].tolist()
            while len(generated)<n:
                prefix=ids.shape[1]+len(generated)-1;self.start.fill_(prefix)
                if n-len(generated)<k+1:
                    self.replay('full',1);generated.append(int(self.token.item()));tail+=1;continue
                candidate=None
                if proposal:
                    lookups+=1;candidate=ngram_candidates(prefix_ids+generated,k)
                    hits+=int(candidate is not None)
                    if candidate is None and proposal=='only':
                        self.replay('full',1);generated.append(int(self.token.item()));tail+=1;continue
                if profile:
                    events=[torch.cuda.Event(enable_timing=True) for _ in range(4)]
                    wall=time.perf_counter();events[0].record()
                if candidate is not None:
                    self.inputs[k+1][:,:1].copy_(self.token)
                    self.inputs[k+1][:,1:].copy_(torch.tensor([candidate],device='cuda',dtype=torch.long))
                elif fused:self.draft_graphs[action,k].replay()
                else:
                    self.inputs[k+1][:,:1].copy_(self.token)
                    for j in range(k):
                        self.replay(action,1);self.drafts[:,j:j+1].copy_(self.token)
                    self.inputs[k+1][:,1:].copy_(self.drafts[:,:k])
                if profile:events[1].record()
                self.start.fill_(prefix)
                if profile:events[2].record()
                verified=self.replay('full',k+1)
                if profile:events[3].record()
                proposed,target=torch.stack([self.inputs[k+1][0],verified[0]]).tolist()
                new,accepted=accept_with_bonus(proposed[1:],target)
                generated.extend(new);hist[accepted]+=1;accepted_total+=accepted
                rounds+=1;bonus+=int(accepted==k);rejected+=int(accepted<k)
                self.token.fill_(new[-1])
                if profile:stages.append(dict(draft_gpu_ms=events[0].elapsed_time(events[1]),
                    verify_gpu_ms=events[2].elapsed_time(events[3]),round_wall_ms=(time.perf_counter()-wall)*1000,accepted=accepted))
            torch.cuda.synchronize();d_ms=(time.perf_counter()-began)*1000
        assert len(generated)==n
        if rounds:assert accepted_total+rounds+tail==n-1 and sum(hist)==rounds
        return dict(tokens=generated,prefill_ms=p_ms,decode_ms=d_ms,d_tokens=n-1,rounds=rounds,
            accepted=accepted_total,rejected=rejected,bonus=bonus,tail=tail,accept_histogram=hist,
            ngram_lookups=lookups,ngram_hits=hits,stages=stages)


def summarize(records,definitions,baseline='uniform75'):
    groups=defaultdict(list)
    for r in records:groups[r['id']].append(r)
    result={}
    for method in definitions:
        comparisons={}
        for ref in dict.fromkeys([baseline,'r02','ar']):
            if ref not in definitions:continue
            rows=[]
            for key,rs in groups.items():
                a=[r['outputs'][ref] for r in rs];b=[r['outputs'][method] for r in rs]
                rows.append(dict(id=key,dataset=rs[0]['dataset'],d_tokens=a[0]['d_tokens'],
                    baseline_ms=float(np.median([v['decode_ms'] for v in a])),
                    spec_ms=float(np.median([v['decode_ms'] for v in b])),
                    equal=all(x['tokens']==y['tokens'] for x,y in zip(a,b)),
                    baseline_repeat_stable=all(v['tokens']==a[0]['tokens'] for v in a),
                    spec_repeat_stable=all(v['tokens']==b[0]['tokens'] for v in b)))
            comparisons['vs_'+ref]=paired_summary(rows)
            if ref==baseline:comparisons['per_prompt']=rows
        outputs=[r['outputs'][method] for r in records]
        hist=np.array([v['accept_histogram'] for v in outputs]).sum(0).tolist()
        rounds=sum(hist)
        comparisons['acceptance']=dict(histogram=hist,rounds=rounds,
            survival=[sum(hist[j:])/rounds for j in range(1,len(hist))] if rounds else [],
            conditional=[sum(hist[j:])/sum(hist[j-1:]) if sum(hist[j-1:]) else None for j in range(1,len(hist))] if rounds else [],
            mean_committed=1+sum(j*v for j,v in enumerate(hist))/rounds if rounds else None,
            ngram_hits=sum(v['ngram_hits'] for v in outputs),ngram_lookups=sum(v['ngram_lookups'] for v in outputs))
        if any(v.get('variable_k') for v in outputs):
            khist=defaultdict(int)
            for v in outputs:
                for k,count in v.get('k_histogram',{}).items():khist[str(k)]+=count
            comparisons['acceptance'].update(conditional=None,survival=None,k_histogram=dict(khist),
                note='Variable K: pooled accepted-count histogram is not a position-conditional acceptance probability.')
        result[method]=comparisons
    return result


def evaluate(h,runner,rows,definitions,out,phase='validation',repeats=3,baseline='uniform75'):
    records=[]
    with (out/f'{phase}.jsonl').open('w') as stream:
        for i,row in enumerate(rows):
            ids=h.ids(row['prompt']);order=list(definitions)
            random.Random(930320+i).shuffle(order)
            for name in order:runner.generate(ids,**definitions[name])
            for repeat in range(repeats):
                offset=(i+repeat*3)%len(order)
                outputs={name:runner.generate(ids,**definitions[name]) for name in order[offset:]+order[:offset]}
                record=dict(id=row['id'],dataset=row['dataset'],repeat=repeat,outputs=outputs)
                records.append(record);stream.write(json.dumps(record)+'\n');stream.flush()
            print(phase.upper(),i+1,len(rows),flush=True)
    stats=summarize(records,definitions,baseline=baseline);dump(out/f'{phase}_summary.json',stats)
    for name,s in stats.items():print('SUMMARY',name,json.dumps(s['vs_'+baseline]),flush=True)
    return stats


def metadata():
    return dict(gpu=subprocess.check_output(['nvidia-smi'],text=True),physical_gpu=os.getenv('CUDA_VISIBLE_DEVICES'),
                torch=torch.__version__,code_revision=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                code_status=subprocess.check_output(['git','status','--short'],text=True),strict_lossless=False)
