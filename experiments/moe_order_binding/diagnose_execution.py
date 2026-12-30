"""Post-hoc bounded diagnostic of unexpectedly low program accuracy.

First eight discovery views only. Not a replacement test or a new mask search.
Compare whole-prompt native forward and cache split; then algebraically collapse
the same programs and remove distractors. No change to primary outputs.
"""
import argparse
import json
from pathlib import Path
import time

import torch

from collect import Observer, score, dump
from tasks import execute


def shorter(row):
    instructions=[]; seen=set()
    for reg,op,c in row["instructions"]:
        if op=="+":
            if reg in seen:
                continue
            seen.add(reg)
            instructions.append((reg,op,sum(row["additions"])%10))
        else:
            instructions.append((reg,op,c))
    final,_=execute(row["initial"],instructions)
    assert final[row["query"]]==row["answer"]
    names=row["names"]
    code="\n".join(f"{names[r]} = ({names[r]} {op} {c}) % 10;" for r,op,c in instructions)
    out=dict(row)
    out["prompt"]=row["prompt"].replace(row["code"],code)
    return out


def direct(row):
    v=row["initial"][row["query"]];s=sum(row["additions"])%10;m=row["multiplier"]
    formula=f"(({v} + {s}) * {m}) % 10" if row["label"]==0 else f"({v} * {m} + {s}) % 10"
    out=dict(row)
    out["prompt"]=(f"Compute {formula}. % 10 means remainder modulo 10. Return one digit only."
                   if row["variant"]==0 else f"计算 {formula}。% 10 表示除以10的余数。只回复一个数字。")
    return out


@torch.inference_mode()
def main(root):
    start=time.monotonic();root=Path(root)
    assert not (root/"execution_diagnostic.json").exists()
    rows=[json.loads(s) for s in (root/"outputs.jsonl").read_text().splitlines()][:8]
    assert len(rows)==8 and all(r["group"]==0 for r in rows)
    obs=Observer();results=[]
    for row in rows:
        obs.begin(row)
        split=obs.last(enabled=False)
        # Both paths use original weights and native experts, no recording.
        whole=obs.model(input_ids=obs.ids,use_cache=False,logits_to_keep=1).logits.reshape(-1).float()
        result=dict(id=row["id"],answer=row["answer"],original=row["baseline"],
             cache_split=score(obs,split),whole_prompt=score(obs,whole),
             same_split_token_as_collection=int(split.argmax())==row["baseline"]["token_id"],
             same_whole_and_split_token=int(split.argmax())==int(whole.argmax()),
             max_abs_whole_split_logits=float((split-whole).abs().max()))
        for name,transform in (("collapsed_four_updates",shorter),("direct_expression",direct)):
            changed=transform(row);obs.begin(changed)
            result[name]=dict(prompt=changed["prompt"],score=score(obs,obs.last(enabled=False)))
        results.append(result)
        print(json.dumps(dict(completed=len(results),total=8)),flush=True)
    summary=dict(n=8,scope="First 8 discovery views; post-hoc diagnostic, not independent confirmation",
         original_correct=sum(r["original"]["correct"] for r in results),
         cache_split_correct=sum(r["cache_split"]["correct"] for r in results),
         whole_prompt_correct=sum(r["whole_prompt"]["correct"] for r in results),
         collapsed_correct=sum(r["collapsed_four_updates"]["score"]["correct"] for r in results),
         direct_correct=sum(r["direct_expression"]["score"]["correct"] for r in results),
         whole_split_token_agreements=sum(r["same_whole_and_split_token"] for r in results),
         elapsed_seconds=time.monotonic()-start,gpu_hours=(time.monotonic()-start)/3600)
    dump(root/"execution_diagnostic.json",dict(summary=summary,rows=results))
    print(json.dumps(summary,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root");main(p.parse_args().root)
