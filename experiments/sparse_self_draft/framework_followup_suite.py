"""A fixed followup confirmation schedule, not a configuration search."""
import json
import argparse
from pathlib import Path
import subprocess

from framework_followup_run import ROOT,C,PY


def main():
    p=argparse.ArgumentParser();p.add_argument('--phase',choices=['confirmation','regression'],default='confirmation');args=p.parse_args()
    jobs=[('b1_attention','candidate'),('b1_original','original'),
          ('b2_original','original'),('b2_attention','candidate'),
          ('b3_attention','candidate'),('b3_original','original'),
          ('native32','native'),('dflash32','dflash')]
    if args.phase=='regression':
        jobs=[('long_attention','candidate'),('long_original','original'),
              ('quality_original','original'),('quality_attention','candidate'),
              ('profile_g6_original','profile'),('profile_g6_attention','profile')]
    plan=C/(args.phase+'_plan.json');assert not plan.exists()
    commands=[]
    for name,mode in jobs:
        cmd=[PY,'framework_followup_run.py','--name',name,'--mode',mode,'--gpu','6',
             '--per-domain','2' if args.phase=='regression' else '8',
             '--repeats','3' if mode in ('native','dflash') or name.startswith('long_') else '1']
        if mode=='candidate' or name=='profile_g6_attention':cmd+=['--attention-w8']
        if name.startswith('long_'):cmd+=['--tokens','256']
        if name.startswith('quality_'):cmd+=['--quality']
        commands.append(cmd)
    plan.write_text(json.dumps(dict(jobs=commands,
        purpose='32 development prompts, three independent process blocks; fixed attention W8/K8' if args.phase=='confirmation' else '8 prompts x256 tokens, existing112 naturalEOS quality, and8-prompt diagnostic; fixed configuration',
        changes_after_screen='none; existing development set, not fresh holdout'),indent=2)+'\n')
    for cmd in commands:
        code=subprocess.run(cmd,cwd=ROOT).returncode
        if code:raise SystemExit(code)


if __name__=='__main__':main()
