"""Common CUDA-graph/static-KV baseline and sparse self-speculative decoding."""
import argparse
import json
from pathlib import Path
import random
import subprocess
import time

import numpy as np
import torch
from transformers.cache_utils import StaticCache

from probe import DATASETS, MANIFEST, Probe, dump, prefix_agreement


def accept_with_bonus(draft, verified):
    assert len(verified) == len(draft)+1
    accepted = prefix_agreement(draft, verified[:len(draft)])
    return draft[:accepted]+[verified[accepted]], accepted


def timer(fn, rounds=8):
    for _ in range(2):
        fn()
    torch.cuda.synchronize()
    values=[]
    for _ in range(rounds):
        start=time.perf_counter()
        fn()
        torch.cuda.synchronize()
        values.append((time.perf_counter()-start)*1000)
    return float(np.median(values))


@torch.inference_mode()
def screen_experts(h):
    if not h.moe:
        return dict(selected='dense', candidates=[])
    m=h.body.layers[24].mlp
    gen=torch.Generator(device='cuda').manual_seed(31571)
    inputs={n:torch.randn(1,n,h.config.hidden_size,device='cuda',dtype=torch.bfloat16,generator=gen) for n in (1,5,9)}
    h.config._experts_implementation='eager'
    h.action='full'
    refs={n:m(x).float() for n,x in inputs.items()}
    results=[]
    for backend in ('eager','batched_mm','grouped_mm'):
        h.config._experts_implementation=backend
        row=dict(backend=backend, eager_ms={}, graph_ms={}, relative_error={})
        try:
            for n,x in inputs.items():
                fn=lambda:m(x)
                out=fn().float()
                row['relative_error'][str(n)]=float(torch.linalg.vector_norm(out-refs[n])/torch.linalg.vector_norm(refs[n]).clamp_min(1e-9))
                assert torch.isfinite(out).all() and row['relative_error'][str(n)]<.05
                row['eager_ms'][str(n)]=timer(fn)
            if backend == 'eager':
                row['not_captured']='data-dependent Python expert loop'
            else:
                for n,x in inputs.items():
                    stream=torch.cuda.Stream()
                    stream.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(stream):
                        for _ in range(3):
                            m(x)
                    torch.cuda.current_stream().wait_stream(stream)
                    torch.cuda.synchronize()
                    graph=torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        y=m(x)
                    row['graph_ms'][str(n)]=timer(graph.replay,20)
                    assert torch.isfinite(y).all()
                    del graph,y
        except Exception as exc:
            row['error']=repr(exc)
        results.append(row)
        print(json.dumps(row),flush=True)
    viable=[r for r in results if 'error' not in r and len(r['graph_ms'])==3]
    if not viable:
        raise RuntimeError(f'No installed capturable expert backend: {results}')
    selected=min(viable,key=lambda r:4*r['graph_ms']['1']+r['graph_ms']['5'])['backend']
    h.config._experts_implementation=selected
    return dict(selected=selected,candidates=results,rule='minimum 4*single-token + five-token graph layer latency')


class GraphRunner:
    def __init__(self,h,rate,rescue,ks,max_cache=512):
        self.h,self.rate,self.rescue,self.ks=h,rate,rescue,ks
        self.max_cache=max_cache
        self.cache=StaticCache(config=h.config,max_cache_len=max_cache)
        self.cache.early_initialization(batch_size=1,num_heads=h.config.num_key_value_heads,
            head_dim=h.config.head_dim,dtype=torch.bfloat16,device=torch.device('cuda'))
        self.start=torch.zeros((),device='cuda',dtype=torch.long)
        self.token=torch.zeros((1,1),device='cuda',dtype=torch.long)
        self.kv_positions=torch.arange(max_cache,device='cuda')
        self.inputs={q:torch.zeros((1,q),device='cuda',dtype=torch.long) for q in {1,*[k+1 for k in ks]}}
        self.inputs[1]=self.token
        self.offsets={q:torch.arange(q,device='cuda') for q in self.inputs}
        self.graphs,self.outputs={},{}
        self.drafts=torch.empty((1,max(ks)),device='cuda',dtype=torch.long)
        self.history=torch.empty((1,256),device='cuda',dtype=torch.long)
        for handle in h.handles:
            handle.remove()
        h.handles=[]
        for action,q in [('full',1),('base',1),(rescue,1)]+[('full',k+1) for k in ks]:
            self.capture(action,q)

    def body_forward(self,ids,positions):
        mask=self.kv_positions.view(1,-1)<=positions.reshape(-1,1)
        mask=mask[None,None]
        # These installed model implementations expose different mask APIs.
        attention_mask=mask if self.h.moe else {'full_attention':mask}
        out=self.h.body(input_ids=ids,position_ids=positions,attention_mask=attention_mask,
                        past_key_values=self.cache,use_cache=True)
        return out.last_hidden_state

    def forward(self,action,q):
        self.h.action,self.h.rate,self.h.capture=action,self.rate,False
        for layer in self.cache.layers:
            layer.cumulative_length.copy_(self.start)
        positions=(self.start+self.offsets[q]).view(1,-1)
        hidden=self.body_forward(self.inputs[q],positions)
        logits=self.h.model.lm_head(hidden)
        tokens=logits.argmax(-1)
        if q==1:
            self.token.copy_(tokens)
        self.start.add_(q)
        return tokens

    @torch.inference_mode()
    def capture(self,action,q):
        stream=torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                self.start.zero_()
                self.forward(action,q)
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        self.start.zero_()
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            result=self.forward(action,q)
        self.graphs[action,q],self.outputs[action,q]=graph,result
        print(f'captured action={action}, tokens={q}',flush=True)

    def replay(self,action,q):
        self.graphs[action,q].replay()
        return self.outputs[action,q]

    @torch.inference_mode()
    def prefill(self,ids):
        for layer in self.cache.layers:
            layer.cumulative_length.zero_()
        self.start.zero_()
        self.h.action='full'
        # batched_mm gathers weights per token/expert pair; bound its transient
        # memory during prefill. Both baseline and speculative runs use this.
        chunk=16 if self.h.moe else ids.shape[1]
        for lo in range(0,ids.shape[1],chunk):
            hi=min(lo+chunk,ids.shape[1])
            positions=torch.arange(lo,hi,device='cuda').view(1,-1)
            hidden=self.body_forward(ids[:,lo:hi],positions)
        self.token.copy_(self.h.model.lm_head(hidden[:,-1:]).argmax(-1))
        self.start.fill_(ids.shape[1])

    @torch.inference_mode()
    def generate(self,ids,n=64,action='full',k=0,eager=False,force_reject=False,profile=False):
        assert ids.shape[1]+n+max(self.ks)+1 <= self.max_cache and n<=256
        torch.cuda.synchronize()
        before=time.perf_counter()
        self.prefill(ids)
        self.history[:,0:1].copy_(self.token)
        torch.cuda.synchronize()
        prefill_ms=(time.perf_counter()-before)*1000
        started=time.perf_counter()
        rounds,accepted_total,rejected,bonus,forced,tail=0,0,0,0,0,0
        stages=[]
        if action=='full':
            for pos in range(1,n):
                if eager:
                    self.forward('full',1)
                else:
                    self.replay('full',1)
                self.history[:,pos:pos+1].copy_(self.token)
            torch.cuda.synchronize()
            decode_ms=(time.perf_counter()-started)*1000
            generated=self.history[0,:n].tolist()
        else:
            # First token conversion is intentionally included in D; subsequent
            # accept/reject and KV logical rewinds are also in the timed region.
            generated=self.token[0].tolist()
            while len(generated)<n:
                prefix=ids.shape[1]+len(generated)-1
                self.start.fill_(prefix)
                if n-len(generated)<k+1:
                    self.replay('full',1)
                    generated.append(int(self.token.item()))
                    tail+=1
                    continue
                self.inputs[k+1][:,0:1].copy_(self.token)
                if profile:
                    events=[torch.cuda.Event(enable_timing=True) for _ in range(4)]
                    round_started=time.perf_counter()
                    events[0].record()
                for j in range(k):
                    self.replay(action,1)
                    self.drafts[:,j:j+1].copy_(self.token)
                if profile:
                    events[1].record()
                if force_reject:
                    self.drafts[:,0].add_(1).remainder_(self.h.config.vocab_size)
                    forced+=1
                self.inputs[k+1][:,1:].copy_(self.drafts[:,:k])
                self.start.fill_(prefix)
                if profile:
                    events[2].record()
                verified=self.replay('full',k+1)
                if profile:
                    events[3].record()
                # One host synchronization for both proposal and verification.
                pair=torch.stack([self.inputs[k+1][0],verified[0]]).tolist()
                new,accepted=accept_with_bonus(pair[0][1:],pair[1])
                generated.extend(new)
                accepted_total+=accepted
                rejected+=int(accepted<k)
                bonus+=int(accepted==k)
                rounds+=1
                self.token.fill_(new[-1])
                if profile:
                    stages.append(dict(draft_gpu_ms=events[0].elapsed_time(events[1]),
                        verify_gpu_ms=events[2].elapsed_time(events[3]),
                        round_wall_ms=(time.perf_counter()-round_started)*1000,accepted=accepted))
            torch.cuda.synchronize()
            decode_ms=(time.perf_counter()-started)*1000
        eos=self.h.model.generation_config.eos_token_id
        eos=eos if isinstance(eos,list) else [eos]
        return dict(tokens=generated,prefill_ms=prefill_ms,decode_ms=decode_ms,d_tokens=n-1,
                    rounds=rounds,accepted=accepted_total,rejected=rejected,bonus=bonus,forced=forced,tail=tail,
                    stages=stages,
                    eos_present=any(t in eos for t in generated))


@torch.inference_mode()
def load_dense_masks(h,previous,rate):
    if h.moe:
        return
    keep=json.loads((previous/'masks.json').read_text())['keep_blocks'][str(rate)]
    h.packed[rate]={}
    for li,layer in enumerate(h.body.layers):
        indices=torch.tensor([256*b+c for b in keep[str(li)] for c in range(256)],device='cuda')
        m=layer.mlp
        h.packed[rate][li]=(m.gate_proj.weight[indices].contiguous(),m.up_proj.weight[indices].contiguous(),
                            m.down_proj.weight[:,indices].contiguous())


def fresh_data(h,smoke):
    old=json.loads(MANIFEST.read_text())
    excluded_ids,excluded_text=set(),set()
    for name in ('dense_main','moe_main'):
        source=Path(__file__).parent/'results'/name/'dataset.json'
        for rows in json.loads(source.read_text()).values():
            for r in rows:
                excluded_ids.add((r['dataset'],r['source_id']))
                excluded_text.add(' '.join(r['prompt'].split()).casefold())
    result={}
    for si,split in enumerate(('validation','test')):
        result[split]=[]
        for di,dataset in enumerate(DATASETS):
            # Plumbing smokes use the training pool, never the held-out runtime
            # validation/test prompts used to select or report performance.
            pool=[r for r in old['train' if smoke else split] if r['dataset']==dataset]
            random.Random(20260930+di+si*100).shuffle(pool)
            chosen=0
            for r in pool:
                key=(r['dataset'],r['source_id'])
                text=' '.join(r['prompt'].split()).casefold()
                if key in excluded_ids or text in excluded_text or h.ids(r['prompt']).shape[1]>384:
                    continue
                result[split].append(dict(r,id=f'{split}:{dataset}:{r["source_id"]}',split=split))
                excluded_ids.add(key); excluded_text.add(text)
                chosen+=1
                if chosen==(1 if smoke else (2 if split=='validation' else 8)):
                    break
            assert chosen==(1 if smoke else (2 if split=='validation' else 8))
    return result


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--model',required=True)
    parser.add_argument('--previous',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--experts',choices=('auto','batched_mm','local_fused'),default='auto')
    parser.add_argument('--fused-norms',action='store_true')
    parser.add_argument('--fast-attention',action='store_true')
    parser.add_argument('--draft-bits',type=int,choices=(0,4,8),default=0)
    parser.add_argument('--quant-layers',type=int,help='Quantize only the first N MoE draft layers to bound VRAM.')
    parser.add_argument('--dataset',type=Path,help='Reuse an explicit manifest for paired engineering comparisons.')
    parser.add_argument('--validation-only',action='store_true')
    parser.add_argument('--frozen-policy',type=Path,help='Use an already selected policy; do not reselect on this run.')
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    repository=Path(__file__).parent
    revision=subprocess.check_output(['git','-C',str(repository),'rev-parse','HEAD'],text=True).strip()
    dirty=bool(subprocess.check_output(['git','-C',str(repository),'status','--porcelain'],text=True).strip())
    torch.set_num_threads(4)
    torch.manual_seed(129)
    started=time.monotonic()
    h=Probe(args.model)
    for handle in h.handles:
        handle.remove()
    h.handles=[]
    if args.experts=='auto':
        backend=screen_experts(h)
    else:
        assert h.moe
        if args.experts=='local_fused':
            from expert_kernels import register
            register()
        h.config._experts_implementation=args.experts
        backend=dict(selected=args.experts,candidates=[],rule='explicit engineering variant')
    norm_count=0
    if args.fused_norms:
        from runtime_kernels import install_norms
        norm_count=install_norms(h)
    attention_count=0
    if args.fast_attention:
        from decode_attention import install_attention
        attention_count=install_attention(h)
    dump(args.out/'backend_screen.json',backend)
    previous=json.loads((args.previous/'frozen_policy.json').read_text())
    rate,rescue=previous['rate'],previous['static_action']
    load_dense_masks(h,args.previous,rate)
    draft_bytes=0
    if args.draft_bits:
        assert not h.moe or args.experts=='local_fused'
        from quant_draft import install_draft_quant
        draft_bytes=install_draft_quant(h,rate,args.draft_bits,args.quant_layers)
    ks,n=([2],16) if args.smoke else ([2,4,8],64)
    runner=GraphRunner(h,rate,rescue,ks)
    data=json.loads(args.dataset.read_text()) if args.dataset else fresh_data(h,args.smoke)
    dump(args.out/'dataset.json',data)
    dump(args.out/'metadata.json',dict(model=args.model,backend=backend['selected'],rate=rate,rescue=rescue,ks=ks,
         tokens=n,ignore_eos=True,max_cache=runner.max_cache,smoke=args.smoke,torch=torch.__version__,
         fused_norms=norm_count,fast_attention=attention_count,dataset_source=str(args.dataset) if args.dataset else None,
         draft_bits=args.draft_bits,draft_quant_bytes=draft_bytes,
         quant_layers=(args.quant_layers or h.n) if args.draft_bits else 0,
         code_revision=revision,code_dirty=dirty,
         gpu=torch.cuda.get_device_name(),previous=str(args.previous),protocol='RUNTIME_PROTOCOL.md'))
    # Same static-cache computation, graph vs eager; repeated reset and forced
    # rejection are tested on one validation prompt, before timing selection.
    ids=h.ids(data['validation'][0]['prompt'])
    eager=runner.generate(ids,n,action='full',eager=True)
    baseline=runner.generate(ids,n,action='full')
    again=runner.generate(ids,n,action='full')
    # Use full target as drafter to isolate cache rollback from sparsity.
    runner.graphs['full_draft',1]=runner.graphs['full',1]
    runner.outputs['full_draft',1]=runner.outputs['full',1]
    rejection=runner.generate(ids,n,action='full_draft',k=ks[0],force_reject=True)
    checks=dict(eager=eager,graph=baseline,repeated=again,forced_rejection=rejection,
                graph_eager_equal=eager['tokens']==baseline['tokens'],reset_equal=again['tokens']==baseline['tokens'],
                forced_rejection_equal=rejection['tokens']==baseline['tokens'])
    dump(args.out/'checks.json',checks)
    assert checks['graph_eager_equal'] and checks['reset_equal'], 'graph or cache reset changes greedy output'
    assert rejection['forced']>0 and rejection['rejected']==rejection['rounds'], 'forced rejection was not exercised'
    # Batch/serial BF16 ties may affect forced equality; record, never hide them.
    configs=[dict(name=f'{label}_k{k}',action=action,k=k) for label,action in [('base','base'),('rescue',rescue)] for k in ks]
    validation=[]
    for i,row in enumerate([] if args.frozen_policy else data['validation']):
        ids=h.ids(row['prompt'])
        full=runner.generate(ids,n)
        order=configs[i%len(configs):]+configs[:i%len(configs)]
        for cfg in order:
            result=runner.generate(ids,n,action=cfg['action'],k=cfg['k'])
            validation.append(dict(id=row['id'],dataset=row['dataset'],config=cfg['name'],result=result,baseline=full,
                                   equal=result['tokens']==full['tokens']))
        print(f'validation {i+1}/{len(data["validation"])}',flush=True)
    dump(args.out/'validation.json',validation)
    if args.frozen_policy:
        prior=json.loads(args.frozen_policy.read_text())
        chosen={k:prior[k] for k in ('name','action','k')}
        assert chosen in configs
    else:
        chosen=min(configs,key=lambda c:sum(r['result']['decode_ms'] for r in validation if r['config']==c['name']))
    dump(args.out/'frozen_policy.json',dict(**chosen,selection='reused frozen policy' if args.frozen_policy else 'minimum total validation D time',
         source=str(args.frozen_policy) if args.frozen_policy else None,candidates=configs))
    print('FROZEN '+json.dumps(chosen),flush=True)
    if args.validation_only:
        dump(args.out/'completion.json',dict(status='validation_complete',elapsed_seconds=time.monotonic()-started,
             peak_gpu_memory_gb=torch.cuda.max_memory_allocated()/1e9))
        print('VALIDATION COMPLETE',flush=True)
        return
    rounds=1 if args.smoke else 3
    with (args.out/'test.jsonl').open('w') as stream:
        for i,row in enumerate(data['test']):
            ids=h.ids(row['prompt'])
            # Warm both paths at this prompt, outside timing records.
            runner.generate(ids,n)
            runner.generate(ids,n,action=chosen['action'],k=chosen['k'])
            for repeat in range(rounds):
                outputs={}
                for label in (('baseline','spec') if (i+repeat)%2==0 else ('spec','baseline')):
                    outputs[label]=runner.generate(ids,n,**({} if label=='baseline' else dict(action=chosen['action'],k=chosen['k'])))
                record=dict(id=row['id'],dataset=row['dataset'],repeat=repeat,**outputs,
                            equal=outputs['baseline']['tokens']==outputs['spec']['tokens'])
                stream.write(json.dumps(record,ensure_ascii=False)+'\n'); stream.flush()
            print(f'test {i+1}/{len(data["test"])}',flush=True)
    # Instrumented diagnostics are separate from all selection/test timings.
    profiles=[]
    for dataset in DATASETS:
        row=next(r for r in data['validation'] if r['dataset']==dataset)
        profiles.append(dict(id=row['id'],dataset=dataset,result=runner.generate(
            h.ids(row['prompt']),n,action=chosen['action'],k=chosen['k'],profile=True)))
    dump(args.out/'stage_profiles.json',profiles)
    dump(args.out/'completion.json',dict(status='complete',elapsed_seconds=time.monotonic()-started,
         peak_gpu_memory_gb=torch.cuda.max_memory_allocated()/1e9))
    print('COMPLETE',flush=True)


if __name__=='__main__':
    main()
