"""Sequential, resource-checked followup runner; existing results never overwritten."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time
import signal

ROOT=Path(__file__).resolve().parent
C=ROOT/'results/framework_followup_20260930'
PY='/data1/workspace/jingzhe/LLM/LLM-Inference/experiments/dual_gpu_pipeline/.venv-vllm030/bin/python'


def save(path,value):path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')


def main():
    p=argparse.ArgumentParser();p.add_argument('--name',required=True)
    p.add_argument('--mode',choices=['profile','original','candidate','native','dflash'],required=True)
    p.add_argument('--per-domain',type=int,default=2);p.add_argument('--repeats',type=int,default=1)
    p.add_argument('--tokens',type=int,default=64);p.add_argument('--concurrency',type=int,default=1)
    p.add_argument('--w8-bo',type=int,choices=[1,2,4,8,16])
    p.add_argument('--attention-w8',action='store_true')
    p.add_argument('--gpu',default='6')
    p.add_argument('--quality',action='store_true')
    args=p.parse_args();C.mkdir(exist_ok=True,parents=True)
    out=C/args.name;assert not out.exists(),out
    mapping=dict(line.strip().split(', ') for line in subprocess.check_output(
        ['nvidia-smi','--query-gpu=index,uuid','--format=csv,noheader'],text=True).splitlines())
    occupied=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True)
    assert mapping[args.gpu] not in occupied,f'GPU {args.gpu} occupied; no other process will be stopped'
    source=ROOT/('results/longrun_20260930/framework_quality_inputs.json' if args.quality else 'results/longrun_20260930/framework_inputs.json')
    split='development' if args.quality else 'validation'
    data=json.loads(source.read_text());rows=data[split];counts={};selected=[]
    for r in rows:
        domain=r['dataset'];counts[domain]=counts.get(domain,0)+1
        if args.quality or counts[domain]<=args.per_domain:selected.append(r)
    inputs=C/(args.name+'_inputs.json');assert not inputs.exists()
    save(inputs,{split:selected,'source':str(source),'scope':'existing development prompts, not a new holdout'})
    mode=args.mode if args.mode in ('native','dflash') else 'custom_sparse'
    cmd=[PY,'roadmap_long_framework.py','--mode',mode,'--out',str(out),
        '--inputs',str(inputs),'--split','validation','--concurrency',str(args.concurrency),
        '--repeats',str(args.repeats),'--tokens',str(args.tokens),'--epoch','framework_followup',
        '--custom-width','100','--custom-k','8']
    if args.quality:
        assert args.mode in ('original','candidate','native','dflash')
        cmd=[PY,'roadmap_long_framework_quality.py','--mode',mode,'--out',str(out),
             '--inputs',str(inputs),'--epoch','framework_followup']
    if args.mode in ('profile','candidate'):cmd+=['--proposer-module','framework_followup_proposer']
    env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=args.gpu,CUDA_HOME='/usr/local/cuda-13.0',
        PATH=str(Path(PY).parent)+':/usr/local/cuda-13.0/bin:'+env['PATH'],VLLM_DO_NOT_TRACK='1',
        VLLM_LOGGING_LEVEL='WARNING',HF_HUB_DISABLE_PROGRESS_BARS='1',
        VLLM_CACHE_ROOT='/tmp/roadmap_vllm_cache_custom',VLLM_RPC_BASE_PATH='/tmp/roadmap_vllm_rpc_custom',
        FOLLOWUP_PROFILE='1' if args.mode=='profile' else '0')
    env.pop('FOLLOWUP_W8_BO',None)
    if args.w8_bo:
        assert args.mode in ('profile','candidate')
        env['FOLLOWUP_W8_BO']=str(args.w8_bo)
    env['FOLLOWUP_ATTENTION_W8']='1' if args.attention_w8 else '0'
    if args.attention_w8:assert args.mode in ('profile','candidate')
    for file in ('framework_followup_run.py','framework_followup_kernels.py','framework_followup_proposer.py','framework_followup_attention.py'):
        snapshot=C/(args.name+'_'+file);assert not snapshot.exists()
        snapshot.write_bytes((ROOT/file).read_bytes())
    status=dict(command=cmd,args=vars(args),started=time.time(),environment={k:v for k,v in env.items() if k.startswith('FOLLOWUP_')})
    save(C/(args.name+'_status.json'),status)
    print('START',args.name,flush=True)
    with (C/(args.name+'.log')).open('x') as log:
        proc=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        while proc.poll() is None:
            time.sleep(2)
            processes=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True)
            foreign=[]
            for line in processes.splitlines():
                uuid,pid=line.strip().split(', ')
                if uuid!=mapping[args.gpu]:continue
                try:
                    if os.getpgid(int(pid))!=proc.pid:foreign.append(int(pid))
                except ProcessLookupError:pass
            if foreign:
                status['resource_interference']=dict(foreign_pids=foreign,time=time.time(),action='terminate only own experiment process group')
                if proc.poll() is None:os.killpg(proc.pid,signal.SIGTERM)
                break
        code=proc.wait()
    status.update(exit_code=code,ended=time.time());save(C/(args.name+'_status.json'),status)
    print('END',args.name,code,flush=True);raise SystemExit(code)


if __name__=='__main__':main()
