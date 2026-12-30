"""Reuse the prior verified native observer; never modify prior files."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
import transformers

from tasks import dataset, audit_tokens, SEED

BASE=Path(__file__).resolve().parent.parent/"moe_module_probe_20261012"
sys.path.insert(0,str(BASE))
from probe import Observer, MODEL, LAYERS, dump


def score(observer,logits):
    token=int(logits.argmax())
    target=observer.digits[observer.answer]
    logp=logits.double().log_softmax(-1)
    top=logits.topk(2)
    alternative=top.values[0] if int(top.indices[0])!=target else top.values[1]
    return dict(token_id=token,token=observer.tokenizer.decode([token]),correct=token==target,
                valid_digit=token in observer.digits,logp=float(logp[target]),
                gold_margin=float(logits[target]-alternative),digit_logp=logp[observer.digits].cpu().tolist())


def main(output,audit_only=False):
    start=time.monotonic()
    output=Path(output); output.mkdir(parents=True,exist_ok=False)
    rows=dataset()
    tokenizer=transformers.AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    audit=audit_tokens(rows,tokenizer)
    dump(output/"dataset.json",rows); dump(output/"data_audit.json",audit)
    print(json.dumps({k:v for k,v in audit.items() if k!="comparisons"}),flush=True)
    if audit_only:
        return
    dump(output/"environment.json",dict(model=MODEL,torch=torch.__version__,transformers=transformers.__version__,
         numpy=np.__version__,seed=SEED,cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
         layers_one_based=[l+1 for l in LAYERS],max_gpu_seconds=3600,model_training=False,
         observer_source=str(BASE/"probe.py")))
    observer=Observer()
    smoke=[]
    for ix in [0,1,2,3]:
        observer.begin(rows[ix])
        native=observer.last(enabled=False)
        recorded=observer.last()
        replay=observer.last(enabled=False)
        smoke.append(dict(id=rows[ix]["id"],exact_recording=torch.equal(native,recorded),
                          exact_replay=torch.equal(native,replay),max_logit_delta=float((native-recorded).abs().max())))
        dump(output/"smoke.json",smoke)
        assert torch.equal(native,recorded) and torch.equal(native,replay)
    expert_ids=[]; weights=[]; activations=[]; correct=0
    with (output/"outputs.jsonl").open("w") as stream:
        for i,row in enumerate(rows):
            if time.monotonic()-start>3600:
                raise TimeoutError("One GPU-hour limit reached")
            observer.begin(row); logits=observer.last()
            e,w,a=observer.packed()
            expert_ids.append(e); weights.append(w); activations.append(a)
            metrics=score(observer,logits); correct+=metrics["correct"]
            result=dict(**row,input_ids=observer.ids[0].cpu().tolist(),baseline=metrics)
            stream.write(json.dumps(result,ensure_ascii=False)+"\n"); stream.flush()
            if (i+1)%16==0 or i+1==len(rows):
                np.savez_compressed(output/"features.npz",expert_ids=np.stack(expert_ids),weights=np.stack(weights),
                                    activations=np.stack(activations),layers=np.array(LAYERS))
                print(json.dumps(dict(completed=i+1,total=len(rows),correct=correct,elapsed=time.monotonic()-start)),flush=True)
    dump(output/"run_summary.json",dict(n=len(rows),correct=correct,elapsed_seconds=time.monotonic()-start,
         gpu_hours=(time.monotonic()-start)/3600,max_memory_bytes=torch.cuda.max_memory_allocated(),
         gpu_name=torch.cuda.get_device_name(),common_probe_token=observer.common_token))


if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("--out",required=True); p.add_argument("--audit-only",action="store_true")
    a=p.parse_args(); main(a.out,a.audit_only)
