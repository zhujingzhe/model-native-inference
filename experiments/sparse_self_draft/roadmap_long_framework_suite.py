"""Sequential framework jobs; preserve failures and never overlap timed runs."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time

ROOT=Path(__file__).resolve().parent
C=ROOT/'results/longrun_20260930'
PY='/data1/workspace/jingzhe/LLM/LLM-Inference/experiments/dual_gpu_pipeline/.venv-vllm030/bin/python'


def main():
    p=argparse.ArgumentParser();p.add_argument('plan',type=Path);args=p.parse_args()
    jobs=json.loads(args.plan.read_text());results=[]
    for job in jobs:
        name=job['name'];out=C/name
        assert not out.exists(),f'Preserve existing run: {out}'
        devices=job.get('gpus','1').split(',')
        mapping=dict(line.strip().split(', ') for line in subprocess.check_output(
            ['nvidia-smi','--query-gpu=index,uuid','--format=csv,noheader'],text=True).splitlines())
        occupied=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True)
        assert not any(mapping[gpu] in occupied for gpu in devices),f'RequestedGPUoccupied; stop without modifying anyprocess: {devices}'
        env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=job.get('gpus','1'),CUDA_HOME='/usr/local/cuda-13.0',
            PATH=str(Path(PY).parent)+':/usr/local/cuda-13.0/bin:'+env['PATH'],VLLM_DO_NOT_TRACK='1',
            VLLM_LOGGING_LEVEL='WARNING',HF_HUB_DISABLE_PROGRESS_BARS='1',
            VLLM_CACHE_ROOT='/tmp/roadmap_vllm_cache_custom',VLLM_RPC_BASE_PATH='/tmp/roadmap_vllm_rpc_custom')
        cmd=[PY,job.get('script','roadmap_long_framework.py'),'--epoch',job.get('epoch','post_resource_event'),'--out',str(out),*job['args']]
        print('START',name,flush=True);began=time.time()
        with (C/(name+'.log')).open('w') as log:
            status=subprocess.run(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT).returncode
        results.append(dict(name=name,command=cmd,started=began,ended=time.time(),exit_code=status))
        args.plan.with_suffix('.status.json').write_text(json.dumps(results,indent=2)+'\n')
        print('END',name,status,flush=True)


if __name__=='__main__':main()
