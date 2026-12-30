"""R21/R22/R23/R29/R30 mature-backend comparison, installed vLLM only.

Run with inference1/.venv-vllm030/bin/python, never the prototype environment.
Includes an explicit custom sparse proposer bridge and matched native controls.
"""
import argparse
import asyncio
import importlib.metadata
import json
import os
from pathlib import Path
import random
import statistics
import subprocess
import time


CAMPAIGN=Path(__file__).resolve().parent/'results/longrun_20260930'


def save(path,value):path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')


async def generate(engine,row,request_id,n,logprobs_count=0):
    from vllm import SamplingParams
    from vllm.sampling_params import RequestOutputKind
    params=SamplingParams(temperature=0,max_tokens=n,ignore_eos=True,detokenize=False,
                          output_kind=RequestOutputKind.DELTA,seed=9303221,logprobs=logprobs_count or None)
    began=time.perf_counter();first=None;tokens=[];arrivals=[];first_chunk=0;probabilities=[]
    async for output in engine.generate(prompt={'prompt_token_ids':row['input_ids']},sampling_params=params,request_id=request_id):
        now=time.perf_counter()
        for result in output.outputs:
            new=list(result.token_ids)
            if new and first is None:first=now;first_chunk=len(new)
            tokens.extend(new);arrivals.extend([now-began]*len(new))
            if logprobs_count and new:
                assert result.logprobs is not None and len(result.logprobs)==len(new)
                probabilities.extend([{str(token):dict(logprob=float(value.logprob),rank=None if value.rank is None else int(value.rank)) for token,value in r.items()} for r in result.logprobs])
    end=time.perf_counter()
    assert len(tokens)==n and first is not None,(len(tokens),n)
    assert not logprobs_count or len(probabilities)==len(tokens)
    return dict(id=row['id'],dataset=row['dataset'],tokens=tokens,prefill_ms=(first-began)*1000,
        decode_ms=(end-first)*1000,total_ms=(end-began)*1000,d_tokens=n-1,
        first_chunk_tokens=first_chunk,arrival_seconds=arrivals,**({'top_logprobs':probabilities} if logprobs_count else {}))


async def run(args):
    import vllm
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.v1.engine.async_llm import AsyncLLM
    data=json.loads(args.inputs.read_text())
    rows=data[args.split];spec=None
    if args.split=='test':
        assert (CAMPAIGN/'final_selection.json').exists(),'Freeze every development decision before test'
    if args.mode=='ngram':spec=dict(method='ngram',num_speculative_tokens=2,prompt_lookup_min=2,prompt_lookup_max=4)
    if args.mode=='draft':spec=dict(method='draft_model',model='/data1/hf_models/Qwen3-4B',num_speculative_tokens=2,draft_tensor_parallel_size=args.tp)
    if args.mode=='dflash':spec=dict(method='dflash',model=str(CAMPAIGN/'external_baselines/models/dflash'),num_speculative_tokens=15)
    proposer_module=getattr(args,'proposer_module','roadmap_long_vllm_proposer')
    if args.mode.startswith('custom_'):spec=dict(method='custom_class',model=proposer_module+'.SparseProposer',num_speculative_tokens=args.custom_k)
    kw=dict(model='/data1/hf_models/Qwen3-8B',dtype='bfloat16',tensor_parallel_size=args.tp,
        max_model_len=1024,max_num_seqs=16,max_num_batched_tokens=4096,
        kv_cache_memory_bytes=3*1024**3,enable_prefix_caching=False,enforce_eager=False,
        seed=9303221,generation_config='vllm',trust_remote_code=False,disable_log_stats=True)
    if spec:kw['speculative_config']=spec
    if args.legacy:kw['async_scheduling']=False
    if args.mode.startswith('custom_'):kw['worker_extension_cls']=proposer_module+'.SparseWorkerExtension'
    if args.dp==2:
        assert args.tp==1 and args.mode=='native'
        kw.update(data_parallel_size=2,data_parallel_size_local=2,data_parallel_backend='mp')
    out=args.out;out.mkdir(exist_ok=False,parents=True)
    (out/Path(__file__).name).write_bytes(Path(__file__).read_bytes())
    if args.mode.startswith('custom_'):(out/'roadmap_long_vllm_proposer.py').write_bytes(Path('roadmap_long_vllm_proposer.py').read_bytes())
    if args.mode.startswith('custom_') and proposer_module!='roadmap_long_vllm_proposer':
        source=Path(proposer_module+'.py');(out/source.name).write_bytes(source.read_bytes())
    design=dict(mode=args.mode,tp=args.tp,dp=args.dp,legacy_runner=args.legacy,concurrency=args.concurrency,repeats=args.repeats,tokens=args.tokens,
        custom_width_percent=args.custom_width,custom_k=args.custom_k,
        inputs=str(args.inputs),split=args.split,requests_per_repeat=len(rows),
        logprobs_count=args.logprobs_count,timing_evidence=args.logprobs_count==0,
        evaluation_epoch=args.epoch,
        target='Qwen3-8B BF16, frozen chat-tokenized inputs, greedy, ignore EOS, no prefix caching',
        workload=f'{len(rows)} requests in deterministic shuffled synchronized waves; no HTTP, startup/tokenization/warmup excluded',
        primary='At concurrency 1 paired D vs native; at higher concurrency batch makespan throughput plus request P/D percentiles',
        slo_grid=dict(ttft_ms=[100,500],tpot_ms=[15,30]),
        warning='Illustrative SLO grid, not a production SLA. Custom modes use an explicit draft scratch/read-only native KV bridge; other modes are native baselines.',
        engine_args=kw,versions={p:importlib.metadata.version(p) for p in ('vllm','torch','transformers','triton')},
        vllm_module=vllm.__file__,upstream_revision=subprocess.check_output(['git','-C','/data1/workspace/jingzhe/LLM/LLM-Inference/experiments/dual_gpu_pipeline/vllm_migration/upstream','rev-parse','HEAD'],text=True).strip(),
        gpu_before=subprocess.check_output(['nvidia-smi'],text=True),visible_devices=os.getenv('CUDA_VISIBLE_DEVICES'))
    save(out/'design.json',design)
    started=time.monotonic();engine=AsyncLLM.from_engine_args(AsyncEngineArgs(**kw));records=[];waves=[]
    try:
        if args.mode.startswith('custom_'):save(out/'proposer_bind.json',await engine.collective_rpc('roadmap_bind',kwargs=dict(mode=args.mode,width=args.custom_width,k=args.custom_k)))
        for c in args.concurrency:
            await asyncio.gather(*[generate(engine,row,f'warm-{c}-{i}',args.tokens,args.logprobs_count) for i,row in enumerate(rows[:c])])
            print('WARM_COMPLETE',args.mode,'C',c,flush=True)
            for repeat in range(args.repeats):
                order=list(rows);random.Random(9303221+repeat).shuffle(order)
                round_start=time.perf_counter()
                for lo in range(0,len(order),c):
                    wave=order[lo:lo+c];wall=time.perf_counter()
                    values=await asyncio.gather(*[generate(engine,row,f'{c}-{repeat}-{lo+i}',args.tokens,args.logprobs_count) for i,row in enumerate(wave)])
                    duration=time.perf_counter()-wall
                    for r in values:r.update(concurrency=c,repeat=repeat,wave=lo//c)
                    records.extend(values);waves.append(dict(concurrency=c,repeat=repeat,wave=lo//c,requests=len(wave),seconds=duration))
                    save(out/'records.json',records);save(out/'waves.json',waves)
                print('FRAMEWORK',args.mode,'TP',args.tp,'C',c,'repeat',repeat+1,'seconds',time.perf_counter()-round_start,flush=True)
        summary={}
        for c in args.concurrency:
            rs=[r for r in records if r['concurrency']==c];ws=[w for w in waves if w['concurrency']==c]
            wall=sum(w['seconds'] for w in ws)
            percentile=lambda values,p:sorted(values)[round((len(values)-1)*p)]
            groups={r['id']:[x for x in rs if x['id']==r['id']] for r in rs}
            summary[str(c)]=dict(requests=len(rs),tokens_per_second=len(rs)*args.tokens/wall,
                tokens_per_gpu_second=len(rs)*args.tokens/wall/(args.tp*args.dp),
                gpu_seconds_per_generated_token=wall*(args.tp*args.dp)/(len(rs)*args.tokens),
                d_ms_per_token=sum(r['decode_ms'] for r in rs)/sum(r['d_tokens'] for r in rs),
                post_first_chunk_ms_per_token=sum(r['decode_ms'] for r in rs)/sum(args.tokens-r['first_chunk_tokens'] for r in rs),
                ttft_ms={str(p):percentile([r['prefill_ms'] for r in rs],p) for p in (.5,.95,.99)},
                tpot_ms={str(p):percentile([r['decode_ms']/r['d_tokens'] for r in rs],p) for p in (.5,.95,.99)},
                total_ms={str(p):percentile([r['total_ms'] for r in rs],p) for p in (.5,.95,.99)},
                repeat_stable_prompts=sum(all(v['tokens']==g[0]['tokens'] for v in g) for g in groups.values()),
                first_chunk_one=sum(r['first_chunk_tokens']==1 for r in rs),
                illustrative_goodput={f'ttft{ttft}_tpot{tpot}':sum(r['prefill_ms']<=ttft and r['decode_ms']/r['d_tokens']<=tpot for r in rs)/wall
                    for ttft in (100,500) for tpot in (15,30)})
        save(out/'summary.json',summary)
        if args.mode.startswith('custom_'):save(out/'proposer_status.json',await engine.collective_rpc('roadmap_status'))
        save(out/'completion.json',dict(status='complete',seconds=time.monotonic()-started,
            gpu_end=subprocess.check_output(['nvidia-smi'],text=True)))
    finally:engine.shutdown()


def main():
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['native','ngram','draft','dflash','custom_off','custom_sparse','custom_load'],required=True)
    p.add_argument('--tp',type=int,choices=[1,2],default=1);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--dp',type=int,choices=[1,2],default=1)
    p.add_argument('--concurrency',nargs='+',type=int,default=[1,2,4,8,16]);p.add_argument('--repeats',type=int,default=3)
    p.add_argument('--tokens',type=int,default=64)
    p.add_argument('--logprobs-count',type=int,choices=[0,2],default=0)
    p.add_argument('--epoch',default='initial')
    p.add_argument('--inputs',type=Path,default=CAMPAIGN/'framework_inputs.json');p.add_argument('--split',choices=['validation','test'],default='validation')
    p.add_argument('--custom-width',type=int,choices=[75,100],default=75);p.add_argument('--custom-k',type=int,choices=[1,2,3,4,8],default=2)
    p.add_argument('--proposer-module',default='roadmap_long_vllm_proposer')
    p.add_argument('--legacy',action='store_true')
    args=p.parse_args();assert all(c in (1,2,4,8,16) for c in args.concurrency)
    if args.mode.startswith('custom_'):args.legacy=True
    if args.legacy:os.environ['VLLM_USE_V2_MODEL_RUNNER']='0'
    else:os.environ['VLLM_USE_V2_MODEL_RUNNER']='1'
    if os.getenv('VLLM_RPC_BASE_PATH'):Path(os.environ['VLLM_RPC_BASE_PATH']).mkdir(parents=True,exist_ok=True)
    asyncio.run(run(args))


if __name__=='__main__':main()
