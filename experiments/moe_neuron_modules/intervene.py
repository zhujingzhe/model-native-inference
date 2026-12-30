"""Equal active budget local intervention, selections frozen before loading held-out rows."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from probe import Observer, dump
from analyze import grouped_ci


def channel_dict(selection, op, method):
    result={}
    for expert, record in selection["experts"].items():
        if method == "task":
            channels=record["task"][str(op)]["channels"]
        elif method == "mismatch":
            channels=record["task"][str((op+1)%4)]["channels"]
        elif method == "magnitude":
            channels=record["magnitude"]
        else:
            channels=record["random"][method.split("_")[1]]
        assert len(channels)==len(set(channels))==16
        result[int(expert)]=channels
    return result


def summarize(rows):
    methods=["task","mismatch","magnitude"]+[f"random_{i}" for i in range(5)]
    groups=[r["group"] for r in rows]
    summary={}
    for method in methods:
        rr=[r[method] for r in rows]
        summary[method]=dict(n=len(rows),correct=sum(s["correct"] for s in rr),
             new_errors=sum(r["baseline"]["correct"] and not r[method]["correct"] for r in rows),
             repairs=sum(not r["baseline"]["correct"] and r[method]["correct"] for r in rows),
             changed_tokens=sum(r["baseline"]["token_id"]!=r[method]["token_id"] for r in rows),
             logp_change=grouped_ci([r[method]["logp"]-r["baseline"]["logp"] for r in rows],groups))
    random_delta=np.array([[r[f"random_{i}"]["logp"]-r["baseline"]["logp"] for i in range(5)] for r in rows]).mean(1)
    task_delta=np.array([r["task"]["logp"]-r["baseline"]["logp"] for r in rows])
    summary["task_minus_random_mean_logp_change"]=grouped_ci(task_delta-random_delta,groups)
    summary["task_minus_magnitude_logp_change"]=grouped_ci([
        r["task"]["logp"]-r["magnitude"]["logp"] for r in rows],groups)
    summary["task_minus_mismatch_logp_change"]=grouped_ci([
        r["task"]["logp"]-r["mismatch"]["logp"] for r in rows],groups)
    summary["baseline_correct"]=sum(r["baseline"]["correct"] for r in rows)
    summary["mean_perturbed_channels"]=float(np.mean([r["perturbed_channels"] for r in rows]))
    summary["zero_perturbation_rows"]=sum(r["perturbed_channels"]==0 for r in rows)
    return summary


def main(root):
    start=time.monotonic()
    root=Path(root)
    selection=json.loads((root/"frozen_intervention_selection.json").read_text())
    rows=[json.loads(s) for s in (root/"outputs.jsonl").read_text().splitlines()]
    rows=[r for r in rows if 20<=r["group"]<28 and r["variant"]>=2]
    assert len(rows)==64
    assert not set(r["id"] for r in rows)&set(selection["fit_row_ids"])
    if not selection["experts"]:
        dump(root/"intervention_summary.json",dict(status="insufficient expert coverage; skipped"))
        return
    assert not (root/"interventions.jsonl").exists(), "Do not overwrite existing results"
    observer=Observer()
    results=[]
    methods=["task","mismatch","magnitude"]+[f"random_{i}" for i in range(5)]
    with (root/"interventions.jsonl").open("w") as f:
        for ri,row in enumerate(rows):
            if time.monotonic()-start>1800:
                raise TimeoutError("Intervention pilot exceeded 0.5 GPU-hour budget")
            observer.begin(row)
            native=observer.last(enabled=False)
            logits=observer.last()
            assert torch.equal(native,logits), "No-op native mismatch"
            baseline=observer.score(logits)
            assert baseline["token_id"]==row["baseline"]["token_id"], "Baseline changed between collection and intervention"
            active=observer.routes[selection["layer"]-1][0].tolist()
            eligible=[e for e in active if str(e) in selection["experts"]]
            result=dict(id=row["id"],group=row["group"],op=row["op"],variant=row["variant"],
                 baseline=baseline,exact_noop=True,active_experts=active,eligible_experts=eligible,
                 perturbed_channels=16*len(eligible))
            for method in methods:
                channels=channel_dict(selection,row["op"],method)
                intervention=dict(layer=selection["layer"]-1,channels=channels,gain=selection["gain"])
                changed=observer.last(intervention=intervention)
                assert observer.routes[selection["layer"]-1][0].tolist()==active
                result[method]=observer.score(changed)
            results.append(result)
            f.write(json.dumps(result,ensure_ascii=False)+"\n"); f.flush()
            if (ri+1)%8==0:
                print(json.dumps(dict(completed=ri+1,total=len(rows),elapsed=time.monotonic()-start)),flush=True)
    summary=summarize(results)
    summary["elapsed_seconds"]=time.monotonic()-start
    summary["gpu_hours"]=(time.monotonic()-start)/3600
    dump(root/"intervention_summary.json",summary)
    print(json.dumps(summary,indent=2))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(); parser.add_argument("root")
    main(parser.parse_args().root)
