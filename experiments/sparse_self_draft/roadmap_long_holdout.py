"""Run the sealed128 performance holdout only after explicit campaign freeze."""
import argparse
import json
from pathlib import Path
import shutil
import time
import torch
from transformers import AutoTokenizer
from neuron_mask_explore import install_channels
from probe import dump
from roadmap_long_common import CAMPAIGN,CampaignRunner,evaluate,metadata
from roadmap_long_factors import AdaptiveRunner
from roadmap_long_common import setup_dense,summarize
from roadmap_r02 import plan


def frozen():
    path=CAMPAIGN/'final_selection.json';assert path.exists(),'All development decisions must be frozen first'
    policy=json.loads(path.read_text());assert policy['status']=='frozen' and policy['test_opened'] is False
    assert policy['prototype_methods'];return policy


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=CAMPAIGN/'final_holdout')
    p.add_argument('--tokenize-only',action='store_true');args=p.parse_args();policy=frozen()
    data=json.loads((CAMPAIGN/'reserved_holdout.json').read_text());rows=data['test'];assert len(rows)==128
    if args.tokenize_only:
        tok=AutoTokenizer.from_pretrained('/data1/hf_models/Qwen3-8B',local_files_only=True)
        encoded=[]
        for row in rows:
            text=tok.apply_chat_template([dict(role='user',content=row['prompt'])],tokenize=False,add_generation_prompt=True,enable_thinking=False)
            encoded.append(dict(id=row['id'],dataset=row['dataset'],input_ids=tok.encode(text,add_special_tokens=False)))
        dump(CAMPAIGN/'framework_holdout_inputs.json',dict(test=encoded,selection_source='final_selection.json',frozen_policy=policy))
        return
    args.out.mkdir(parents=True,exist_ok=False);began=time.monotonic();torch.set_num_threads(4)
    for name in (__file__,'roadmap_long_common.py','roadmap_long_factors.py'):shutil.copy2(name,args.out/Path(name).name)
    dump(args.out/'policy.json',policy);dump(args.out/'test_access.json',dict(opened_at=time.time(),source='reserved_holdout.json',reason='Single frozen final assessment; no selection on test'))
    h,sizes=setup_dense();sizes['packed_ffn_bytes']['w100']=install_channels(h,plan('w100',[12288]*5,torch.ones(36,12288)))
    definitions=policy['prototype_methods'];ks=sorted({1,*[r['k'] for r in definitions.values() if 'k' in r]})
    runner=AdaptiveRunner(h,.75,5,ks)
    for action in dict.fromkeys(r['action'] for r in definitions.values() if 'action' in r):runner.capture(action,1)
    dump(args.out/'metadata.json',dict(metadata(),**sizes));dump(args.out/'methods.json',definitions)
    evaluate(h,runner,rows,definitions,args.out,phase='test')
    records=[json.loads(line) for line in (args.out/'test.jsonl').read_text().splitlines()]
    dump(args.out/'matched_comparisons.json',{ref:summarize(records,definitions,baseline=ref) for ref in policy['prototype_primary_controls']})
    dump(args.out/'completion.json',dict(status='complete',seconds=time.monotonic()-began,selection_changed=False,prompts=len(rows)))


if __name__=='__main__':main()
