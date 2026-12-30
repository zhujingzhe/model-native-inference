"""Stage A: reproduce existing divergence, isolate shape effects, test fixes."""
import argparse
from collections import Counter
import json
import time
import torch
from recovery_common import ROOT, SOURCE, save, regression_rows, first_difference
from recovery_runtime import setup
from neuron_mask_explore import install_channels


def difference(x, y):
    delta = x.float()-y.float()
    return dict(exact=bool(torch.equal(x, y)), max_abs=float(delta.abs().max()),
                relative_l2=float(delta.norm()/y.float().norm().clamp_min(1e-12)))


@torch.inference_mode()
def position_at(runner, ids, tokens, index):
    """Prepare canonical q1 target cache just before predicting tokens[index]."""
    assert index >= 1
    runner.prefill(ids)
    for i in range(1, index):
        runner.token.fill_(tokens[i-1]); runner.replay('full', 1)
    runner.token.fill_(tokens[index-1])
    return ids.shape[1]+index-1


def snapshot(runner, end):
    return [(l.keys[:, :, :end].clone(), l.values[:, :, :end].clone()) for l in runner.cache.layers]


def restore(runner, values, end):
    for l, (k, v) in zip(runner.cache.layers, values):
        l.keys[:, :, :end].copy_(k); l.values[:, :, :end].copy_(v)
    runner.start.fill_(end)


@torch.inference_mode()
def same_prefix_diagnostic(runner, ids, tokens, index, k):
    prefix = position_at(runner, ids, tokens, index)
    base = snapshot(runner, prefix)
    proposed = tokens[index-1:index+k]
    proposed += [0] * (k+1-len(proposed))
    inputs = torch.tensor([proposed], device='cuda')
    ref_logits=[]; ref_layers=[[] for _ in runner.h.body.layers]
    handles=[]
    for i, layer in enumerate(runner.h.body.layers):
        def hook(m, args, output, _i=i):
            x = output[0] if isinstance(output, tuple) else output
            ref_layers[_i].append(x.clone())
        handles.append(layer.register_forward_hook(hook))
    for token in proposed:
        runner.token.fill_(token); runner.forward('full', 1)
        ref_logits.append(runner.last_logits.clone())
    for h in handles: h.remove()
    reference = torch.cat(ref_logits, dim=1)
    layer_ref = [torch.cat(xs, dim=1) for xs in ref_layers]
    cache_ref = [(l.keys[:, :, prefix:prefix+k+1].clone(),
                  l.values[:, :, prefix:prefix+k+1].clone()) for l in runner.cache.layers]
    results={}
    for style in ('native', 'row_head', 'row_linears'):
        restore(runner, base, prefix)
        predictions, logits = runner.verify(inputs, prefix, style)
        prefix_ok = all(torch.equal(x, l.keys[:, :, :prefix]) and torch.equal(y, l.values[:, :, :prefix])
                        for l,(x,y) in zip(runner.cache.layers,base))
        cache_diff=[dict(layer=i, key=difference(l.keys[:, :, prefix:prefix+k+1], x),
                         value=difference(l.values[:, :, prefix:prefix+k+1], y))
                    for i,(l,(x,y)) in enumerate(zip(runner.cache.layers,cache_ref))]
        restore(runner, base, prefix)
        for l in runner.cache.layers:
            l.keys[:, :, prefix:].zero_(); l.values[:, :, prefix:].zero_()
        _, clean = runner.verify(inputs, prefix, style)
        block_layers=[]; handles=[]
        for layer in runner.h.body.layers:
            handles.append(layer.register_forward_hook(lambda m,a,y: block_layers.append((y[0] if isinstance(y,tuple) else y).clone())))
        restore(runner, base, prefix)
        eager_tokens, eager_logits = runner.verify(inputs, prefix, style, eager=True)
        for h in handles: h.remove()
        reference_ids=reference.argmax(-1)[0].tolist()
        per_position=[]
        for j in range(k+1):
            top_r=reference[0,j].float().topk(2); top_b=logits[0,j].float().topk(2)
            per_position.append(dict(position=j, ref_token=reference_ids[j], block_token=int(predictions[0,j]),
                ref_top2_ids=top_r.indices.tolist(), ref_top2_values=top_r.values.tolist(),
                block_top2_ids=top_b.indices.tolist(), block_top2_values=top_b.values.tolist(),
                logits=difference(logits[0,j],reference[0,j])))
        results[style]=dict(prefix_immutable=prefix_ok, future_clear_exact=bool(torch.equal(logits,clean)),
            graph_eager_tokens_equal=bool(torch.equal(predictions,eager_tokens)),
            graph_eager_logits=difference(eager_logits,logits),
            tokens_equal=bool(torch.equal(predictions,reference.argmax(-1))),
            logits=difference(logits,reference), per_position=per_position, cache=cache_diff,
            layer_hidden=[dict(layer=i,**difference(x,y)) for i,(x,y) in enumerate(zip(block_layers,layer_ref))])
    runner.select_style('native')
    return dict(index=index,k=k,prefix=prefix,forced_input_tokens=proposed,
                construction='same canonical q1 target prefix, identical teacher-forced block, no draft execution',
                styles=results)


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(); p.add_argument('--out',required=True);p.add_argument('--limit',type=int)
    p.add_argument('--diagnostics',type=int,default=24)
    p.add_argument('--styles',nargs='+',choices=['native','row_head','row_linears'],default=['native','row_head','row_linears'])
    p.add_argument('--disable-bf16-reduced-reduction',action='store_true')
    p.add_argument('--resume-from');a=p.parse_args()
    assert 'native' in a.styles
    if a.diagnostics:assert set(a.styles)=={'native','row_head','row_linears'}
    if a.disable_bf16_reduced_reduction:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
    out=ROOT/'results'/a.out;out.mkdir(parents=True,exist_ok=False)
    rows=regression_rows()
    old=[json.loads(x) for x in (SOURCE/'results/test/records.jsonl').read_text().splitlines()]
    old={r['id']:r for r in old if r['repeat']==0}
    old_diff={key for key,r in old.items() if r['outputs']['ar']['tokens']!=r['outputs']['category']['tokens']}
    rows.sort(key=lambda r:(r['id'] not in old_diff,r['id']))
    if a.limit:rows=rows[:a.limit]
    reused=[];diagnostics=[]
    if a.resume_from:
        previous=ROOT/'results'/a.resume_from
        design=json.loads((previous/'design.json').read_text())
        assert design.get('styles',['native','row_head','row_linears'])==a.styles
        assert design.get('allow_bf16_reduced_precision_reduction',True)==torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
        reused=[json.loads(s) for s in (previous/'records.jsonl').read_text().splitlines() if s.strip()][:-2]
        reused_ids={r['id'] for r in reused}
        assert len(reused_ids)==len(reused) and reused_ids<=set(r['id'] for r in rows)
        diagnostics=[r for r in json.loads((previous/'diagnostics.json').read_text()) if r['id'] in reused_ids]
        save(out/'diagnostics.json',diagnostics)
    save(out/'design.json',dict(old_regression_ids=[r['id'] for r in rows],previous_category_differences=len(old_diff),
        final_holdout_accessed=False, target_reference='unchanged q1 BF16 optimized AR, original prefill',
        candidates=['original block','row-wise head only','row-wise existing target linear projections'],
        nonclaim='No new attention/quantization kernels; row-wise candidate overhead measured, no free recheck',
        nominal_gpu_hours_limit=6,diagnostic_limit=a.diagnostics,styles=a.styles,
        allow_bf16_reduced_precision_reduction=torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
        resume_from=a.resume_from,reused_correctness_records=len(reused),discarded_tail_records=2 if a.resume_from else 0,
        timing_evidence=False))
    h,runner,plans=setup()
    for style in a.styles:
        if style!='native':runner.capture_style(style)
    reused_ids={r['id'] for r in reused}
    needed={f'50:category:{r["category"]}' for r in rows if r['id'] not in reused_ids}
    for name in sorted(needed):install_channels(h,plans[name]);runner.capture(name,1)
    save(out/'metadata.json',dict(torch=torch.__version__,gpu=torch.cuda.get_device_name(),
        allocated_bytes=torch.cuda.memory_allocated(),cache_capacity=runner.max_cache,
        masks=str(SOURCE/'masks/plans.pt'),new_target_parameters=False))
    records=list(reused);began=time.time();reused_ids={r['id'] for r in reused}
    with (out/'records.jsonl').open('x') as stream:
        for r in reused:stream.write(json.dumps(r)+'\n')
        stream.flush()
        for i,row in enumerate(rows):
            if row['id'] in reused_ids:continue
            ids=torch.tensor([row['input_ids']],device='cuda');runner.select_style('native')
            ref=runner.generate(ids,n=64,action='full')
            outputs={}
            for style in a.styles:
                runner.select_style(style)
                for label,action,k in [('fullw8_k8','100:fullw8',8),('category_k4',f'50:category:{row["category"]}',4)]:
                    value=runner.generate(ids,n=64,action=action,k=k)
                    value['first_difference']=first_difference(ref['tokens'],value['tokens'])
                    outputs[f'{style}:{label}']=value
            runner.select_style('native')
            repeated=runner.generate(ids,n=64,action='full')
            record=dict(id=row['id'],category=row['category'],reference=ref,outputs=outputs,
                        reference_repeat_equal=ref['tokens']==repeated['tokens'],
                        reference_matches_old=ref['tokens']==old[row['id']]['outputs']['ar']['tokens'])
            stream.write(json.dumps(record)+'\n');stream.flush();records.append(record)
            index=outputs['native:category_k4']['first_difference']
            if index is not None and len(diagnostics)<a.diagnostics:
                result=same_prefix_diagnostic(runner,ids,ref['tokens'],index,4)
                diagnostics.append(dict(id=row['id'],**result));save(out/'diagnostics.json',diagnostics)
            counts={m:sum(r['outputs'][m]['first_difference'] is not None for r in records) for m in outputs}
            print('A_PROGRESS',i+1,len(rows),counts,'elapsed',round(time.time()-began,1),flush=True)
    summary=dict(prompts=len(records),mismatches=counts,
        reference_repeats_stable=all(r['reference_repeat_equal'] for r in records),
        reference_old_matches=sum(r['reference_matches_old'] for r in records),
        diagnostics=len(diagnostics),stage_A_passed=False,
        note='Sequence regression and same-prefix diagnosis only. State/EOS tests and candidate cost still required.')
    save(out/'summary.json',summary);print('A_SUMMARY',json.dumps(summary),flush=True)


if __name__=='__main__':main()
