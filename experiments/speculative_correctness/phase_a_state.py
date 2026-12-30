"""Directed GPU state tests and an actual first-divergence cache attribution."""
import argparse
import json
import torch
from recovery_common import ROOT, save, regression_rows, first_difference
from recovery_runtime import setup, natural_generate
from phase_a import position_at, snapshot, restore, difference
from runtime_followup import accept_with_bonus
from neuron_mask_explore import install_channels


@torch.inference_mode()
def first_round_trace(runner, ids, action, k, reference):
    runner.select_style('native');runner.prefill(ids)
    generated=[int(runner.token.item())]
    while len(generated)+k+1 <= len(reference):
        prefix=ids.shape[1]+len(generated)-1
        runner.inputs[k+1][:,:1].copy_(runner.token);runner.start.fill_(prefix)
        for j in range(k):
            runner.replay(action,1);runner.drafts[:,j:j+1].copy_(runner.token)
        runner.inputs[k+1][:,1:].copy_(runner.drafts[:,:k]);runner.start.fill_(prefix)
        verified=runner.replay('full',k+1)
        proposed,target=torch.stack([runner.inputs[k+1][0],verified[0]]).tolist()
        new,accepted=accept_with_bonus(proposed[1:],target)
        expected=reference[len(generated):len(generated)+len(new)]
        if new!=expected:
            actual_prefix=snapshot(runner,prefix)
            native_logits=runner.logits['full',k+1].clone()
            next_index=len(generated)
            position_at(runner,ids,reference,next_index)
            canonical=snapshot(runner,prefix)
            prefix_diff=[dict(layer=i,key=difference(x,u),value=difference(y,v))
                for i,((x,y),(u,v)) in enumerate(zip(actual_prefix,canonical))]
            comparisons={}
            inputs=torch.tensor([proposed],device='cuda')
            for origin,state in [('actual_block_history',actual_prefix),('canonical_q1_history',canonical)]:
                restore(runner,state,prefix)
                block,logits=runner.verify(inputs,prefix,'native')
                restore(runner,state,prefix)
                seq=[]
                for t in proposed:
                    runner.token.fill_(t);runner.replay('full',1);seq.append(runner.logits['full',1].clone())
                seq=torch.cat(seq,1)
                comparisons[origin]=dict(block_tokens=block[0].tolist(),sequential_tokens=seq.argmax(-1)[0].tolist(),
                    block_sequential_logits=difference(logits,seq),
                    replay_original_logits=difference(logits,native_logits),
                    positions=[dict(position=j,block_top2=logits[0,j].float().topk(2).values.tolist(),
                                    seq_top2=seq[0,j].float().topk(2).values.tolist()) for j in range(k+1)])
            return dict(first_bad_round_output_index=next_index,first_wrong_position=next_index+first_difference(new,expected),
                committed_prefix_tokens=generated,proposed=proposed,verified=target,new=new,expected=expected,
                accepted=accepted,prefix_layers=prefix_diff,comparisons=comparisons,
                note='Actual first divergent verification round. Prefix differences may accumulate before any token changes.')
        generated.extend(new);runner.token.fill_(new[-1])
    return dict(no_divergent_complete_round=True,checked_tokens=len(generated))


@torch.inference_mode()
def directed(runner, ids, k, anchor):
    runner.select_style('native');ref=runner.generate(ids,n=48,action='full')['tokens']
    index=anchor+1;prefix=position_at(runner,ids,ref,index);canonical=snapshot(runner,prefix)
    results=[]
    for rejected_at in (0,1,k//2,k):
        draft=ref[index:index+k].copy()
        if rejected_at<k:draft[rejected_at]=(draft[rejected_at]+123)%runner.h.config.vocab_size
        inputs=torch.tensor([[ref[index-1],*draft]],device='cuda')
        restore(runner,canonical,prefix)
        target,logits=runner.verify(inputs,prefix,'row_linears')
        new,accepted=accept_with_bonus(draft,target[0].tolist())
        prefix_ok=all(torch.equal(x,l.keys[:,:,:prefix]) and torch.equal(y,l.values[:,:,:prefix])
                      for l,(x,y) in zip(runner.cache.layers,canonical))
        assert accepted==rejected_at,(accepted,rejected_at)
        assert new==ref[index:index+len(new)],(new,ref[index:index+len(new)])
        assert prefix_ok
        runner.start.fill_(prefix+len(new));runner.token.fill_(new[-1]);runner.replay('full',1)
        following=int(runner.token.item())
        assert following==ref[index+len(new)]
        restore(runner,canonical,prefix)
        for l in runner.cache.layers:
            l.keys[:,:,prefix:].zero_();l.values[:,:,prefix:].zero_()
        _,zeroed=runner.verify(inputs,prefix,'row_linears')
        assert torch.equal(logits,zeroed)
        results.append(dict(k=k,anchor=anchor,accepted=accepted,prefix_immutable=True,
                            committed_equal=True,next_after_rollback_equal=True,future_clear_exact=True))
    return results


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',required=True)
    p.add_argument('--regression',default='a_regression');a=p.parse_args()
    out=ROOT/'results'/a.out;out.mkdir(parents=True,exist_ok=False)
    allrows=regression_rows();rows=[next(r for r in allrows if r['category']==c)
        for c in ('math','code','classification','summarization','information_extraction','creative_writing')]
    # Capacity4096 supports later natural2048 contracts; no new test prompts.
    h,runner,plans=setup(max_cache=4096);runner.capture_style('row_linears')
    for c in ('math','code'):
        name=f'50:category:{c}';install_channels(h,plans[name]);runner.capture(name,1)
    state=[]
    for r in rows[:2]:
        ids=torch.tensor([r['input_ids']],device='cuda')
        for k in (4,8):
            for anchor in (0,16):state.extend(dict(id=r['id'],**x) for x in directed(runner,ids,k,anchor))
        save(out/'state_tests.json',state)
    # Near cache end, forced valid vocabulary input, not a task-quality sample.
    ids=torch.tensor([rows[0]['input_ids']],device='cuda')
    long_ids=ids.repeat(1,(4000//ids.shape[1])+1)[:,:4000]
    state.extend(dict(id='synthetic_cache_boundary4000',**x) for x in directed(runner,long_ids,8,16))
    save(out/'state_tests.json',state)
    natural=[]
    for r in rows:
        ids=torch.tensor([r['input_ids']],device='cuda');runner.select_style('native')
        ref=natural_generate(runner,ids,n=256)
        runner.select_style('row_linears');full=natural_generate(runner,ids,'100:fullw8',8,n=256)
        assert ref['tokens']==full['tokens']
        entry=dict(id=r['id'],reference=ref,fullw8=full)
        if r['category'] in ('math','code'):
            category=natural_generate(runner,ids,f'50:category:{r["category"]}',4,n=256)
            assert ref['tokens']==category['tokens'];entry['category']=category
        natural.append(entry);save(out/'natural_regression.json',natural)
        print('NATURAL_STATE',r['id'],len(ref['tokens']),ref['eos'],flush=True)
    # Synthetic stopping token exercises EOS-inside-accepted-block without
    # depending on whether these historical prompts end within256 positions.
    ids=torch.tensor([rows[0]['input_ids']],device='cuda');runner.select_style('native')
    ref=runner.generate(ids,n=32,action='full')['tokens'];original_eos=h.model.generation_config.eos_token_id
    synthetic=[]
    try:
        for index in (2,4,8):
            h.model.generation_config.eos_token_id=ref[index]
            expected=natural_generate(runner,ids,n=32)
            runner.select_style('row_linears');actual=natural_generate(runner,ids,'100:fullw8',8,n=32)
            assert expected['tokens']==actual['tokens'] and actual['eos']
            synthetic.append(dict(eos_token=ref[index],expected_tokens=expected['tokens'],actual_tokens=actual['tokens']))
    finally:h.model.generation_config.eos_token_id=original_eos
    save(out/'synthetic_eos.json',synthetic)
    oldrecords=[json.loads(s) for s in (ROOT/'results'/a.regression/'records.jsonl').read_text().splitlines()]
    chosen=[r for r in oldrecords if r['outputs']['native:fullw8_k8']['first_difference'] is not None][:6]
    traced=[];byid={r['id']:r for r in allrows}
    for r in chosen:
        ids=torch.tensor([byid[r['id']]['input_ids']],device='cuda');runner.select_style('native')
        ref=runner.generate(ids,n=64,action='full')['tokens']
        traced.append(dict(id=r['id'],**first_round_trace(runner,ids,'100:fullw8',8,ref)))
        save(out/'first_divergence.json',traced)
    summary=json.loads((ROOT/'results'/a.regression/'summary.json').read_text())
    passed=summary['prompts']==96 and all(summary['mismatches'][f'row_linears:{m}']==0 for m in ('category_k4','fullw8_k8'))
    passed=passed and summary['reference_repeats_stable'] and summary['reference_old_matches']==96
    result=dict(stage_A_passed=passed,selected_style='row_linears',regression_run=a.regression,directed_state_tests=len(state),
                natural_regression_prompts=len(natural),synthetic_eos_cases=len(synthetic),
                scope='Historical96 fixed64; directed rollback/cache-boundary tests; six naturalEOS/cap256 regression prompts. Not a universal proof or new held-out quality test.',
                next_stage='B_cost_gate' if passed else 'stop_correctness')
    save(out/'summary.json',result);save(ROOT/'stage_a_gate.json',result)
    print('A_GATE',json.dumps(result),flush=True)


if __name__=='__main__':main()
