"""Untimed same-prefix forced-input serial/batch precision diagnostic."""
import argparse
import json
from pathlib import Path

import torch
from probe import Probe, branch_cache, dump, prefix_agreement


@torch.inference_mode()
def run(root):
    meta = json.loads((root/'metadata.json').read_text())
    data = json.loads((root/'dataset.json').read_text())
    prompts = {r['id']:r for rows in data.values() for r in rows}
    records = [json.loads(line) for line in (root/'test.jsonl').read_text().splitlines()]
    cases = []
    for r in records:
        if r['full']['accepted'] != meta['draft_tokens']:
            cases.append((r, r['full']))
    if not cases:
        dump(root/'precision_diagnostic.json',dict(cases=[],note='No full-model batch/serial acceptance mismatch.'))
        return
    h = Probe(meta['model'])
    torch.set_num_threads(4)
    frozen = []
    for r, candidate in cases[:3]:
        ids = h.ids(prompts[r['id']]['prompt'])
        trace = h.teacher(ids,meta['max_new_tokens'],record=False)
        a = r['anchor']
        prefix = torch.cat([ids,torch.tensor([trace['tokens'][:a-1]],device='cuda')],dim=1)
        inputs = torch.tensor([[trace['tokens'][a-1]]+candidate['draft'][:-1]],device='cuda')
        assert trace['tokens'][a:a+meta['draft_tokens']] == r['target'], 'native target trajectory changed on rerun'
        frozen.append((r['id'],a,prefix,inputs,candidate['draft'],trace['cache'],ids.shape[1]))
    result = []
    for dtype in ((torch.bfloat16,) if h.moe else (torch.bfloat16,torch.float32)):
        h.model.to(dtype=dtype)
        for identity,a,prefix,inputs,draft,original_cache,prompt_length in frozen:
            if dtype == torch.bfloat16:
                source = original_cache
            else:
                # Match the original prefill/decode partition, not a new
                # one-shot prefill of the entire generated prefix.
                _,_,source = h.step(prefix[:,:prompt_length-1],None)
                for j in range(prompt_length-1,prefix.shape[1]):
                    _,_,source = h.step(prefix[:,j:j+1],source)
            batch,_,_ = h.step(inputs,branch_cache(source,prefix.shape[1],h.config))
            cache = branch_cache(source,prefix.shape[1],h.config)
            seq = []
            for i in range(inputs.shape[1]):
                logits,_,cache = h.step(inputs[:,i:i+1],cache)
                seq.append(logits)
            seq = torch.cat(seq,dim=1).float()[0]
            batch = batch.float()[0]
            top = seq.topk(2,dim=-1).values
            row = dict(id=identity,anchor=a,dtype=str(dtype),
                       serial_tokens=seq.argmax(-1).tolist(),batch_tokens=batch.argmax(-1).tolist(),
                       max_abs_logit_error=float((seq-batch).abs().max()),
                       mean_abs_logit_error=float((seq-batch).abs().mean()),
                       serial_top2_margin=(top[:,0]-top[:,1]).tolist(),
                       serial_acceptance=prefix_agreement(draft,seq.argmax(-1).tolist()),
                       batch_acceptance=prefix_agreement(draft,batch.argmax(-1).tolist()))
            result.append(row)
            print(json.dumps(row),flush=True)
    dump(root/'precision_diagnostic_matched_cache.json',dict(cases=result,
         note='BF16 reuses original autoregressive prefix KV; FP32 matches prefill/decode partition on frozen tokens. FP32 is diagnostic only, not a rerun of the BF16 benchmark. MoE FP32 omitted because it does not fit one 80GB GPU.'))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('directory',type=Path)
    run(parser.parse_args().directory)
