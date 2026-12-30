"""Join correctness-only shards without dropping or reselecting any prompt."""
import json
from pathlib import Path
import shutil
import time
import torch
from probe import dump
from roadmap_long_common import CAMPAIGN
from roadmap_long_quality import summarize_quality


def main():
    p=CAMPAIGN/'quality';plan=json.loads((p/'shard_plan.json').read_text());data=json.loads((p/'dataset.json').read_text())['development']
    prefix=[json.loads(s) for s in (p/'records_prefix.jsonl').read_text().splitlines()];assert len(prefix)==plan['prefix_rows']
    rows=list(prefix);parts=[];masks=torch.load(p/'intervention_masks.pt',map_location='cpu',weights_only=True)
    for shard in plan['gpu_shards']:
        path=Path(shard['out'])
        rs=[json.loads(s) for s in (path/'records.jsonl').read_text().splitlines()]
        expected=[data[i]['id'] for i in range(shard['start_index'],len(data),shard['stride'])];assert [r['id'] for r in rs]==expected
        if not (path/'completion.json').exists():
            log=(CAMPAIGN/f"quality_gpu{shard['gpu']}.log").read_text()
            assert 'TypeError: Object of type bool is not JSON serializable' in log
            checks=json.loads((path/'state_checks.json').read_text())
            assert all(r['draft_prefix_immutable'] and r['target_prefix_immutable'] and r['cleared_future_logits_exact'] for r in checks['state_checks'])
            dump(path/'summary.json',summarize_quality(rs,list(rs[0]['outputs'])))
            dump(path/'completion.json',dict(status='complete',postprocess_recovered=True,prompts=len(rs),
                reason='All raw generations completed and flushed. Only NumPy boolean in quality-budget summary failed JSON serialization; cast to Pythonfloat/bool and rebuild summary, no inference rerun.',
                timing_evidence=False,physical_gpu=shard['gpu'],torch_version=str(torch.__version__),
                metadata_limit='GPU assignment fromlaunch plan; original end-of-run memory metadata was not produced after summary exception. No memory/performance claim inferred.'))
        completion=json.loads((path/'completion.json').read_text());assert completion['status']=='complete'
        actual=torch.load(path/'intervention_masks.pt',map_location='cpu',weights_only=True)
        assert all(torch.equal(masks[layer][key],actual[layer][key]) for layer in masks for key in masks[layer])
        rows.extend(rs);parts.append(dict(path=str(path),prompts=len(rs),completion=completion,intervention_masks_exact=True))
    keys=[r['id'] for r in rows];assert len(keys)==112==len(set(keys)) and set(keys)=={r['id'] for r in data}
    order={r['id']:i for i,r in enumerate(data)};rows.sort(key=lambda r:order[r['id']]);methods=list(prefix[0]['outputs'])
    assert all(set(r['outputs'])==set(methods) for r in rows)
    assert all(len(r['outputs'][m]['tokens'])<=512 and r['outputs'][m]['correct']==(r['outputs'][m]['parsed_correct'] and r['outputs'][m]['eos']) for r in rows for m in methods)
    assert not (p/'records.jsonl').exists(),'Merged record file already exists; preserve it'
    with (p/'records.jsonl').open('w') as stream:
        for r in rows:stream.write(json.dumps(r,ensure_ascii=False)+'\n')
    dump(p/'summary.json',summarize_quality(rows,methods));original=json.loads((p/'initial_design.json').read_text())
    dump(p/'design.json',dict(original,execution=f'{len(prefix)} completed initial GPU1 prompts plus strided correctness-only shards onphysical GPUs1/2/6/7; every method foroneprompt kept ononeGPU, global rotation andmasks unchanged.',
        timing_evidence=False,timing_rule='All timing fields retained only as diagnostics; no speedup/frontier claim from concurrent correctness shards. A quality-qualified approximation would require separate serial timing.',shard_plan=plan))
    dump(p/'completion.json',dict(status='complete',completed_at=time.time(),prompts=len(rows),methods=methods,prefix_prompts=len(prefix),parts=parts,
        selection_changed=False,timing_evidence=False,intervention_masks_exact_across_all_parts=True))
    shutil.copy2(__file__,p/Path(__file__).name)
    print('QUALITY_MERGED',len(rows),'all masks exact; timings excluded')


if __name__=='__main__':main()
