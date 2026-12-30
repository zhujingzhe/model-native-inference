"""Run one experiment on an idle GPU, stopping only our job on interference."""
import argparse
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from common import ROOT, save


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--name',required=True)
    p.add_argument('--gpu',default='6')
    p.add_argument('command',nargs=argparse.REMAINDER)
    a=p.parse_args();cmd=a.command
    if cmd and cmd[0]=='--':cmd=cmd[1:]
    assert cmd
    out=ROOT/'runs';out.mkdir(exist_ok=True)
    status_path=out/(a.name+'_status.json');assert not status_path.exists()
    mapping=dict(line.strip().split(', ') for line in subprocess.check_output(
        ['nvidia-smi','--query-gpu=index,uuid','--format=csv,noheader'],text=True).splitlines())
    def processes():
        return subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True)
    assert mapping[a.gpu] not in processes(),f'GPU {a.gpu} occupied'
    env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=a.gpu,HF_HUB_DISABLE_PROGRESS_BARS='1',TOKENIZERS_PARALLELISM='false')
    status=dict(command=cmd,gpu=a.gpu,uuid=mapping[a.gpu],started=time.time())
    save(status_path,status)
    with (out/(a.name+'.log')).open('x') as log:
        proc=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        status['pid']=proc.pid;save(status_path,status)
        print('START',a.name,proc.pid,flush=True)
        while proc.poll() is None:
            time.sleep(2)
            foreign=[]
            for line in processes().splitlines():
                uuid,pid=line.strip().split(', ')
                if uuid!=mapping[a.gpu]:continue
                try:
                    if os.getpgid(int(pid))!=proc.pid:foreign.append(int(pid))
                except ProcessLookupError:pass
            if foreign:
                status['interference']=dict(foreign_pids=foreign,time=time.time())
                if proc.poll() is None:os.killpg(proc.pid,signal.SIGTERM)
                break
        code=proc.wait()
    status.update(exit_code=code,ended=time.time());save(status_path,status)
    print('END',a.name,code,flush=True);sys.exit(code)


if __name__=='__main__':main()
