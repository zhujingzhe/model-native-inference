"""Sequential final confirmation; stop on any failure or GPU interference."""
import json
import subprocess
import sys
import time
from common import ROOT, save


def main():
    path=ROOT/'confirmation_status.json';assert not path.exists()
    freeze=json.loads((ROOT/'frozen.json').read_text())
    policy=['--width',str(freeze['width']),'--variant',freeze['variant']]
    commands=[
        ['run_guarded.py','--name','test','--',sys.executable,'evaluate_masks.py','--stage','test','--out','test','--repeats','3',*policy],
        ['analyze_results.py','test'],
        ['run_guarded.py','--name','quality','--',sys.executable,'evaluate_masks.py','--stage','quality','--out','quality',*policy],
        ['grade_quality.py','quality'],
        ['-m','unittest','test_experiment','-v'],
    ]
    status=dict(started=time.time(),completed=[],active=None)
    for cmd in commands:
        status['active']=cmd;save(path,status)
        print('CONFIRM STEP',cmd,flush=True)
        completed=subprocess.run([sys.executable,*cmd],cwd=ROOT)
        if completed.returncode:
            status.update(exit_code=completed.returncode,ended=time.time());save(path,status)
            raise SystemExit(completed.returncode)
        status['completed'].append(cmd)
    status.update(active=None,exit_code=0,ended=time.time());save(path,status)


if __name__=='__main__':main()
