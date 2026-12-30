"""Untimed replay separating stale-KV effects from batch/serial numerics."""
import argparse
import json
from pathlib import Path

import torch

from probe import Probe, dump, prefix_agreement
from runtime_followup import GraphRunner, accept_with_bonus, load_dense_masks


class TracedRunner(GraphRunner):
    def capture(self,action,q):
        captured=[]
        handle=self.h.model.lm_head.register_forward_hook(lambda m,a,y:captured.append(y))
        try:
            super().capture(action,q)
        finally:
            handle.remove()
        if not hasattr(self,'graph_logits'):
            self.graph_logits={}
        self.graph_logits[action,q]=captured[-1]


@torch.inference_mode()
def run(root):
    torch.set_num_threads(4)
    meta=json.loads((root/'metadata.json').read_text())
    checks=json.loads((root/'checks.json').read_text())
    data=json.loads((root/'dataset.json').read_text())
    h=Probe(meta['model'])
    if h.moe:
        if meta['backend']=='local_fused':
            from expert_kernels import register
            register()
        h.config._experts_implementation=meta['backend']
    if meta.get('fused_norms'):
        from runtime_kernels import install_norms
        install_norms(h)
    if meta.get('fast_attention'):
        from decode_attention import install_attention
        install_attention(h)
    load_dense_masks(h,Path(meta['previous']),meta['rate'])
    if meta.get('draft_bits'):
        from quant_draft import install_draft_quant
        install_draft_quant(h,meta['rate'],meta['draft_bits'],meta.get('quant_layers'))
    runner=TracedRunner(h,meta['rate'],meta['rescue'],[2])
    ids=h.ids(data['validation'][0]['prompt'])
    runner.prefill(ids)
    generated=runner.token[0].tolist()
    steps=[]
    k=2
    while len(generated)<meta['tokens']:
        prefix=ids.shape[1]+len(generated)-1
        runner.start.fill_(prefix)
        if meta['tokens']-len(generated)<k+1:
            runner.replay('full',1)
            generated.append(int(runner.token.item()))
            continue
        original=[(layer.keys[:,:,:prefix].clone(),layer.values[:,:,:prefix].clone()) for layer in runner.cache.layers]
        runner.inputs[k+1][:,0:1].copy_(runner.token)
        for j in range(k):
            runner.replay('full',1)
            runner.drafts[:,j:j+1].copy_(runner.token)
        runner.drafts[:,0].add_(1).remainder_(h.config.vocab_size)
        runner.inputs[k+1][:,1:].copy_(runner.drafts[:,:k])
        # Single-token and batched first-position predictions use the EXACT same
        # immutable prefix. This probe writes only the uncommitted current slot.
        runner.token.copy_(runner.inputs[k+1][:,:1])
        runner.start.fill_(prefix)
        runner.replay('full',1)
        single=runner.graph_logits['full',1][0,0].float().clone()
        runner.start.fill_(prefix)
        dirty=runner.replay('full',k+1).clone()
        dirty_logits=runner.graph_logits['full',k+1].float().clone()
        prefix_unchanged=all(torch.equal(layer.keys[:,:,:prefix],kv[0]) and
            torch.equal(layer.values[:,:,:prefix],kv[1]) for layer,kv in zip(runner.cache.layers,original))
        # Remove every speculative/future slot, then recompute the identical
        # full verification. A stale-cache dependency would show up here.
        for layer in runner.cache.layers:
            layer.keys[:,:,prefix:].zero_()
            layer.values[:,:,prefix:].zero_()
        runner.start.fill_(prefix)
        clean=runner.replay('full',k+1)
        clean_logits=runner.graph_logits['full',k+1]
        clean_equal=torch.equal(dirty_logits,clean_logits.float())
        pair=torch.stack([runner.inputs[k+1][0],clean[0]]).tolist()
        new,accepted=accept_with_bonus(pair[0][1:],pair[1])
        top=single.topk(2)
        row=dict(output_position=len(generated),prefix_unchanged=prefix_unchanged,
            cleared_future_logits_exact=clean_equal,
            cleared_future_tokens_exact=torch.equal(dirty,clean),
            serial_token=int(single.argmax()),batch_token=int(dirty_logits[0,0].argmax()),
            serial_top2_margin=float(top.values[0]-top.values[1]),
            batch_top2_margin=float(dirty_logits[0,0].topk(2).values.diff().abs().item()),
            max_abs_logit_error=float((single-dirty_logits[0,0]).abs().max()),
            mean_abs_logit_error=float((single-dirty_logits[0,0]).abs().mean()),accepted=accepted)
        steps.append(row)
        generated.extend(new)
        runner.token.fill_(new[-1])
    result=dict(id=data['validation'][0]['id'],steps=steps,tokens=generated,
        forced_trace_reproduced=generated==checks['forced_rejection']['tokens'],
        first_baseline_difference=prefix_agreement(generated,checks['graph']['tokens']),
        all_committed_prefixes_unchanged=all(s['prefix_unchanged'] for s in steps),
        all_cleared_future_logits_exact=all(s['cleared_future_logits_exact'] for s in steps),
        same_prefix_batch_serial_disagreements=sum(s['serial_token']!=s['batch_token'] for s in steps),
        note='One validation forced-rejection trajectory only; diagnostic, not proof of universal correctness or losslessness.')
    dump(root/'runtime_numerics.json',result)
    print(json.dumps({k:v for k,v in result.items() if k not in ('steps','tokens')},indent=2),flush=True)
    assert result['all_committed_prefixes_unchanged'] and result['all_cleared_future_logits_exact']
    assert result['forced_trace_reproduced']


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('directory',type=Path)
    run(parser.parse_args().directory)
