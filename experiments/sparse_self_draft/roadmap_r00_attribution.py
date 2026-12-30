"""Four-way replay at the actual first output divergence; diagnostic only."""
import argparse
import json
from pathlib import Path
import shutil
import time

import torch

from decode_attention import install_attention
from probe import Probe, dump
from roadmap_r00 import AuditRunner, clear_future, errors, restore, snapshot
from runtime_followup import accept_with_bonus
from runtime_kernels import install_norms


def top(logits):
    values, indices = logits.float().topk(2)
    # topk tie ordering is not argmax's first-index rule. Save the real decision.
    return dict(argmax=int(logits.argmax()), tokens=indices.tolist(),
                values=values.tolist(), margin=float(values[0]-values[1]))


@torch.inference_mode()
def attribute(runner, ids, reference):
    runner.prefill(ids)
    generated = runner.token[0].tolist()
    while len(generated)<64:
        prefix = ids.shape[1]+len(generated)-1
        runner.start.fill_(prefix)
        if 64-len(generated)<3:
            runner.replay('full',1)
            generated.append(int(runner.token.item()))
            continue
        original = snapshot(runner,prefix)
        parts = [runner.token.clone()]
        for _ in range(2):
            parts.append(runner.replay('base',1).clone())
        block = torch.cat(parts,1)
        runner.inputs[3].copy_(block); runner.start.fill_(prefix)
        target = runner.replay('full',3).clone()
        new, accepted = accept_with_bonus(block[0,1:].tolist(),target[0].tolist())
        mismatch = [j for j,t in enumerate(new) if t!=reference[len(generated)+j]]
        if not mismatch:
            generated.extend(new); runner.token.fill_(new[-1]); continue
        j = mismatch[0]; d = len(generated)+j
        actual = runner.graph_logits['full',3][0,j].clone()
        actual_hidden = [v[:,j].clone() for v in runner.hidden['full',3]]
        # C: actual q3, prior committed KV produced by q3.
        logits = dict(spec_kv_q3=actual)
        # B: q1 through this block, same prior committed KV and forced inputs.
        restore(runner,original,prefix); clear_future(runner,prefix)
        for offset in range(j+1):
            runner.start.fill_(prefix+offset); runner.token.copy_(block[:,offset:offset+1])
            runner.replay('full',1)
        logits['spec_kv_q1'] = runner.graph_logits['full',1][0,0].clone()
        # A: ordinary serial AR path at its actual first differing token.
        runner.prefill(ids)
        for position in range(1,d+1):
            runner.replay('full',1)
            assert int(runner.token.item())==reference[position]
        logits['ar_kv_q1'] = runner.graph_logits['full',1][0,0].clone()
        canonical_hidden = [v[:,0].clone() for v in runner.hidden['full',1]]
        canonical = snapshot(runner,prefix)
        # D: q3 replay starting with the canonical AR prefix at the block start.
        clear_future(runner,prefix)
        runner.inputs[3].copy_(block); runner.start.fill_(prefix)
        runner.replay('full',3)
        logits['ar_kv_q3'] = runner.graph_logits['full',3][0,j].clone()
        layers = []
        for li,((sk,sv),(ak,av),sh,ah) in enumerate(zip(original,canonical,actual_hidden,canonical_hidden)):
            layers.append(dict(layer=li, prior_key=errors(ak,sk), prior_value=errors(av,sv),
                               output_hidden=errors(ah,sh)))
        labels = {key:top(value) for key,value in logits.items()}
        assert labels['ar_kv_q1']['argmax']==reference[d]
        assert labels['spec_kv_q3']['argmax']!=reference[d]
        return dict(output_position=d,block_offset=j,block_output_start=len(generated),
                    cache_prefix=prefix,input_tokens=block[0].tolist(),top2=labels,layers=layers,
                    same_q3_prior_kv_changes_top1=labels['ar_kv_q3']['argmax']!=labels['spec_kv_q3']['argmax'],
                    same_spec_prefix_qshape_changes_top1=labels['spec_kv_q1']['argmax']!=labels['spec_kv_q3']['argmax'],
                    errors_vs_canonical_q1={key:errors(logits['ar_kv_q1'],v) for key,v in logits.items()})
    return None


@torch.inference_mode()
def causal_check(runner, ids):
    runner.prefill(ids)
    prefix = ids.shape[1]
    block = runner.token.repeat(1,3)
    runner.inputs[3].copy_(block); runner.start.fill_(prefix)
    runner.replay('full',3)
    original = runner.graph_logits['full',3].clone()
    block[:,2].add_(37).remainder_(runner.h.config.vocab_size)
    runner.inputs[3].copy_(block); runner.start.fill_(prefix)
    runner.replay('full',3)
    assert torch.equal(original[:,:2],runner.graph_logits['full',3][:,:2])
    return dict(future_token_changed=True, earlier_two_logits_exact=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    shutil.copy2(__file__,args.out/Path(__file__).name)
    torch.set_num_threads(4);torch.manual_seed(930)
    began=time.monotonic()
    root=Path('results/r00_audit_20260930')
    data=json.loads((root/'dataset.json').read_text())['diagnostic']
    refs={r['id']:r['ar_tokens'] for r in json.loads((root/'diagnostics.json').read_text()) if r['backend']=='optimized'}
    h=Probe('/data1/hf_models/Qwen3-8B');install_norms(h);install_attention(h)
    runner=AuditRunner(h,.75,5,[2])
    result=[]
    for row in data:
        record=dict(id=row['id'],dataset=row['dataset'],result=attribute(runner,h.ids(row['prompt']),refs[row['id']]))
        assert record['result'] is not None
        result.append(record);dump(args.out/'attribution.json',result)
        print(row['id'],record['result']['output_position'],json.dumps(record['result']['top2']),flush=True)
    dump(args.out/'causal_check.json',causal_check(runner,h.ids(data[0]['prompt'])))
    dump(args.out/'completion.json',dict(status='complete',seconds=time.monotonic()-began))


if __name__=='__main__':main()
