import argparse
import fcntl
import os
import signal
import subprocess
import sys
import time
from pilot_common import ROOT, save, usage, earlier_usage


def main():
    p=argparse.ArgumentParser();p.add_argument('--name',required=True);p.add_argument('--gpu',required=True)
    p.add_argument('--hours',type=float,default=6.);p.add_argument('command',nargs=argparse.REMAINDER);a=p.parse_args()
    cmd=a.command[1:] if a.command[:1]==['--'] else a.command;assert cmd
    mapping=dict(s.split(', ') for s in subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid','--format=csv,noheader'],text=True).splitlines())
    def processes():return [s.split(', ') for s in subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True).splitlines()]
    assert not any(u==mapping[a.gpu] for u,pid in processes()),'GPU occupied'
    runs=ROOT/'runs';runs.mkdir(exist_ok=True);path=runs/(a.name+'_status.json');assert not path.exists()
    with (runs/'budget.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        allowed=min(a.hours,6.-usage(time.time()),48.-earlier_usage()-usage(time.time()));assert allowed>0
        r=dict(started=time.time(),gpu=a.gpu,gpu_uuid=mapping[a.gpu],command=cmd,allowed_seconds=allowed*3600)
        save(path,r)
    proc=None
    def stop():
        if proc is not None and proc.poll() is None:
            os.killpg(proc.pid,signal.SIGTERM)
            try:proc.wait(timeout=10)
            except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait()
    try:
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=a.gpu,PYTHONUNBUFFERED='1',TOKENIZERS_PARALLELISM='false',HF_HUB_DISABLE_PROGRESS_BARS='1')
        with (runs/(a.name+'.log')).open('x') as log:
            proc=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            r['pid']=proc.pid;save(path,r);print('START',a.name,proc.pid,flush=True)
            while proc.poll() is None:
                time.sleep(2);foreign=[]
                for uuid,pid in processes():
                    if uuid!=mapping[a.gpu]:continue
                    try:
                        if os.getpgid(int(pid))!=proc.pid:foreign.append(int(pid))
                    except ProcessLookupError:pass
                if foreign or usage(time.time())>=6. or time.time()-r['started']>=allowed*3600:
                    r['stopped_reason']='interference' if foreign else 'budget';r['foreign_pids']=foreign;stop();break
            r['exit_code']=proc.wait()
    except BaseException as exc:r['driver_error']=repr(exc);stop();raise
    finally:
        r['ended']=time.time();save(path,r)
        save(ROOT/'budget.json',dict(gpu_hours=usage(time.time()),limit=6.,earlier_gpu_hours=earlier_usage()))
    print('END',a.name,r['exit_code'],flush=True);sys.exit(r['exit_code'])


if __name__=='__main__':main()
