"""Natural-EOS development quality check for the strongest framework candidates."""
import argparse
import asyncio
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import time
from roadmap_long_framework import CAMPAIGN,save


async def generate(engine,row,request_id,limit,tokenizer):
    from vllm import SamplingParams
    from vllm.sampling_params import RequestOutputKind
    params=SamplingParams(temperature=0,max_tokens=limit,ignore_eos=False,stop_token_ids=[151645,151643],
        detokenize=False,output_kind=RequestOutputKind.DELTA,seed=9303221)
    began=time.perf_counter();first=None;tokens=[];finish=None;stop=None;first_chunk=0
    async for output in engine.generate(prompt={'prompt_token_ids':row['input_ids']},sampling_params=params,request_id=request_id):
        now=time.perf_counter()
        for value in output.outputs:
            new=list(value.token_ids)
            if new and first is None:first=now;first_chunk=len(new)
            tokens.extend(new)
            if value.finish_reason is not None:finish=value.finish_reason;stop=value.stop_reason
    ended=time.perf_counter();first=ended if first is None else first
    assert len(tokens)<=limit and finish in ('stop','length'),(len(tokens),finish)
    eos=finish=='stop';text=tokenizer.decode(tokens,skip_special_tokens=True)
    from roadmap_long_quality import answer,correct
    parsed=answer(text,row['kind']);ok=correct(parsed,row['gold'],row['kind'])
    return dict(id=row['id'],dataset=row['dataset'],gold=row['gold'],kind=row['kind'],tokens=tokens,text=text,
        eos=eos,truncated=not eos,finish_reason=finish,stop_reason=stop,parsed_answer=parsed,parsed_correct=ok,correct=bool(ok and eos),
        prefill_ms=(first-began)*1000,decode_ms=(ended-first)*1000,total_ms=(ended-began)*1000,
        d_tokens=max(0,len(tokens)-1),first_chunk_tokens=first_chunk)


async def run(args):
    from transformers import AutoTokenizer
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.v1.engine.async_llm import AsyncLLM
    data=json.loads(args.inputs.read_text());rows=data['development'];assert len(rows)==112
    kw=dict(model='/data1/hf_models/Qwen3-8B',dtype='bfloat16',tensor_parallel_size=1,max_model_len=1024,
        max_num_seqs=16,max_num_batched_tokens=4096,kv_cache_memory_bytes=3*1024**3,enable_prefix_caching=False,
        enforce_eager=False,seed=9303221,generation_config='vllm',trust_remote_code=False,disable_log_stats=True)
    if args.mode=='dflash':kw['speculative_config']=dict(method='dflash',model=str(CAMPAIGN/'external_baselines/models/dflash'),num_speculative_tokens=15)
    if args.mode=='custom_sparse':
        kw.update(speculative_config=dict(method='custom_class',model=args.proposer_module+'.SparseProposer',num_speculative_tokens=8),
            worker_extension_cls=args.proposer_module+'.SparseWorkerExtension',async_scheduling=False)
    out=args.out;out.mkdir(parents=True,exist_ok=False)
    (out/Path(__file__).name).write_bytes(Path(__file__).read_bytes())
    if args.mode=='custom_sparse':(out/'roadmap_long_vllm_proposer.py').write_bytes(Path('roadmap_long_vllm_proposer.py').read_bytes())
    if args.mode=='custom_sparse' and args.proposer_module!='roadmap_long_vllm_proposer':
        source=Path(args.proposer_module+'.py');(out/source.name).write_bytes(source.read_bytes())
    save(out/'design.json',dict(mode=args.mode,tp=1,dp=1,legacy_runner=args.mode=='custom_sparse',tokens=512,split='quality_development',
        evaluation_epoch=args.epoch,engine_args=kw,scope='Frozen112 complete-answer development tasks, same inputs asprototypequality; EOS151645/151643 or512 cap; one C1 generation/method/prompt.',
        primary='Frozen lastnumber/fraction numeric parser or exactcopy, AND EOS completion. Any later adjudication separate; no primary overwrite.',
        timing_evidence=False,timing_rule='Single natural-EOS run retained descriptively. Fixed64-token3-repeat finaltest remains primary performance; no quality-speedfrontier claim.',
        reason='Development quality regression; not an independent final quality acceptance.' if args.epoch=='framework_followup' else 'DFlash andfullW8 are leading framework C1 candidates; verify complete answers inactual backend before finalperformance freeze. W75/4B complete framework answers not covered.',
        versions={p:importlib.metadata.version(p) for p in ('vllm','torch','transformers','triton')},gpu_before=subprocess.check_output(['nvidia-smi'],text=True)))
    began=time.monotonic();engine=AsyncLLM.from_engine_args(AsyncEngineArgs(**kw));records=[]
    tokenizer=AutoTokenizer.from_pretrained('/data1/hf_models/Qwen3-8B',local_files_only=True)
    try:
        if args.mode=='custom_sparse':save(out/'proposer_bind.json',await engine.collective_rpc('roadmap_bind',kwargs=dict(mode='custom_sparse',width=100,k=8)))
        await generate(engine,rows[0],'warm',32,tokenizer)
        with (out/'records.jsonl').open('w') as stream:
            for i,row in enumerate(rows):
                result=await generate(engine,row,f'quality-{i}',512,tokenizer);records.append(result)
                stream.write(json.dumps(result,ensure_ascii=False)+'\n');stream.flush()
                print('FRAMEWORK_QUALITY',args.mode,i+1,len(rows),flush=True)
        save(out/'summary.json',dict(n=len(records),correct=sum(r['correct'] for r in records),eos=sum(r['eos'] for r in records),
            truncated=sum(r['truncated'] for r in records),output_tokens=sum(len(r['tokens']) for r in records),
            total_seconds_descriptive_only=sum(r['total_ms'] for r in records)/1000))
        if args.mode=='custom_sparse':save(out/'proposer_status.json',await engine.collective_rpc('roadmap_status'))
        save(out/'completion.json',dict(status='complete',seconds=time.monotonic()-began,timing_evidence=False,prompts=len(records)))
    finally:engine.shutdown()


def main():
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['native','custom_sparse','dflash'],required=True)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--epoch',default='post_resource_event')
    p.add_argument('--inputs',type=Path,default=CAMPAIGN/'framework_quality_inputs.json')
    p.add_argument('--proposer-module',default='roadmap_long_vllm_proposer');args=p.parse_args()
    os.environ['VLLM_USE_V2_MODEL_RUNNER']='0' if args.mode=='custom_sparse' else '1'
    if os.getenv('VLLM_RPC_BASE_PATH'):Path(os.environ['VLLM_RPC_BASE_PATH']).mkdir(parents=True,exist_ok=True)
    asyncio.run(run(args))


if __name__=='__main__':main()
