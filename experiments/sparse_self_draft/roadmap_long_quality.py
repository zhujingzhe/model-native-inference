"""R31/R32 explicitly altered-contract, complete-answer exploratory study."""
import argparse
import json
from pathlib import Path
import random
import re
import time

import numpy as np
import torch
from transformers import AutoTokenizer

from probe import dump
from neuron_mask_explore import install_channels
from roadmap_long_common import CAMPAIGN,CampaignRunner,metadata,setup_dense,ngram_candidates
from roadmap_long_data import ROOT,records
from roadmap_r02 import plan
from roadmap_long_state_checks import check_long_block


def prepare(out):
    out.mkdir(parents=True,exist_ok=False);used=set()
    for s in json.loads((CAMPAIGN/'sampling.json').read_text())['excluded_manifests']:
        for r in records(json.loads(Path(s['path']).read_text())):
            if r['dataset']=='gsm8k':used.add(str(r['source_id']))
    for source in ('dataset.json','reserved_holdout.json'):
        for r in records(json.loads((CAMPAIGN/source).read_text())):
            if r['dataset']=='gsm8k':used.add(str(r['source_id']))
    raw=ROOT/'experiments/dual_gpu_pipeline/results/multidata_predictor_20260923/data/gsm_test.jsonl'
    pool=list(enumerate(json.loads(x) for x in raw.read_text().splitlines()));random.Random(9303231).shuffle(pool)
    tok=AutoTokenizer.from_pretrained('/data1/hf_models/Qwen3-8B',local_files_only=True);rows=[]
    for i,r in pool:
        if f'test:{i}' in used:continue
        chat=tok.apply_chat_template([dict(role='user',content=r['question'])],tokenize=False,add_generation_prompt=True,enable_thinking=False)
        if len(tok.encode(chat,add_special_tokens=False))>384:continue
        rows.append(dict(id=f'quality:gsm8k:test:{i}',dataset='gsm8k',prompt=r['question'],gold=r['answer'].split('####')[-1].strip(),kind='number'))
        if len(rows)==64:break
    assert len(rows)==64
    rng=random.Random(9303232)
    for i in range(32):
        a,b,c=rng.randrange(13,94),rng.randrange(2,17),rng.randrange(3,28)
        if i%2:
            prompt=f'令 x={a}。先将 x 乘以 {b}，再减去 {c}。请只输出最终的整数。';domain='synthetic_math_zh'
        else:
            prompt=f'Start with x={a}. Multiply x by {b}, then subtract {c}. Reply only with the final integer.';domain='synthetic_math_en'
        rows.append(dict(id=f'quality:{domain}:{i}',dataset=domain,prompt=prompt,gold=str(a*b-c),kind='number'))
    for i in range(16):
        answer=f'{rng.choice(["amber","cedar","violet","maple"])}-{rng.randrange(100,999)}'
        prompt=f'请原样输出以下字符串，不要添加其他内容：{answer}' if i%2 else f'Reply with exactly this string and nothing else: {answer}'
        rows.append(dict(id=f'quality:copy:{i}',dataset='copy_control',prompt=prompt,gold=answer,kind='string'))
    dump(out/'dataset.json',dict(development=rows,source=str(raw),scope='64 fresh GSM8K +32 generated arithmetic tracking +16 exact-copy controls; not a broad capability benchmark',
        reserved_performance_test_used=False,selection_seed=9303231))
    print('QUALITY_DATA',len(rows),flush=True)


def answer(text,kind):
    if kind=='string':return text.strip()
    fractions=list(re.finditer(r'\\frac\{(-?[0-9.,]+)\}\{(-?[0-9.,]+)\}',text))
    nums=list(re.finditer(r'-?\d[\d,]*(?:\.\d+)?',text))
    if not nums:return None
    if fractions and fractions[-1].start()<=nums[-1].start()<fractions[-1].end():
        try:return float(fractions[-1].group(1).replace(',',''))/float(fractions[-1].group(2).replace(',',''))
        except (ValueError,ZeroDivisionError):return None
    try:return float(nums[-1].group().replace(',',''))
    except ValueError:return None


def correct(pred,gold,kind):
    if pred is None:return False
    return pred==gold if kind=='string' else abs(pred-float(gold.replace(',','')))<=max(.001,abs(float(gold.replace(',','')))*1.e-6)


def wilson(count,total,z=1.959963984540054):
    p=count/total;den=1+z*z/total;mid=(p+z*z/(2*total))/den
    half=z*np.sqrt(p*(1-p)/total+z*z/(4*total*total))/den
    return max(0,mid-half),min(1,mid+half)


@torch.inference_mode()
def generate(h,runner,ids,method,limit=512):
    variants={'math_boost','math_attenuate','matched_random','high_activation'}
    h.target_variant=method if method in variants else None
    torch.cuda.synchronize();began=time.perf_counter();runner.prefill(ids);tokens=runner.token[0].tolist();torch.cuda.synchronize()
    prefix_ids=ids[0].tolist() if method=='verified_hybrid' else []
    p_ms=(time.perf_counter()-began)*1000;began=time.perf_counter();rounds=0;verified=0;skipped=0;hits=0
    eos=h.model.generation_config.eos_token_id;eos=set(eos if isinstance(eos,list) else [eos]);done=tokens[-1] in eos
    while len(tokens)<limit and not done:
        prefix=ids.shape[1]+len(tokens)-1;runner.start.fill_(prefix)
        k=runner.quality_full_k if method=='verified_full' else 2
        if method in ('verified','verified_full','verified_hybrid','skip_half') and limit-len(tokens)>=k+1:
            first=runner.token.clone();draft=[]
            candidate=ngram_candidates(prefix_ids+tokens,k) if method=='verified_hybrid' else None
            if candidate is not None:
                draft=[torch.tensor([[t]],device='cuda') for t in candidate];hits+=1
            else:
                for _ in range(k):draft.append(runner.replay('w100' if method=='verified_full' else 'w75',1).clone())
            proposed=torch.cat(draft,1)[0].tolist()
            if method=='skip_half' and rounds%2==1:
                new=proposed;skipped+=1
            else:
                from runtime_followup import accept_with_bonus
                runner.inputs[k+1].copy_(torch.cat([first,*draft],1));runner.start.fill_(prefix)
                target=runner.replay('full',k+1)[0].tolist();new,_=accept_with_bonus(proposed,target);verified+=1
            rounds+=1
            for token in new:
                tokens.append(token)
                if token in eos:done=True;break
            runner.token.fill_(tokens[-1])
        else:
            action='w75' if method=='draft_only' else 'target_'+method if method in variants else 'full'
            token=int(runner.replay(action,1).item());tokens.append(token);done=token in eos
    torch.cuda.synchronize();d_ms=(time.perf_counter()-began)*1000;h.target_variant=None
    return dict(tokens=tokens,text=h.tokenizer.decode(tokens,skip_special_tokens=True),eos=done,truncated=not done,
        prefill_ms=p_ms,decode_ms=d_ms,total_ms=p_ms+d_ms,d_tokens=len(tokens)-1,rounds=rounds,verified_rounds=verified,skipped_rounds=skipped,ngram_hits=hits)


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--prepare',action='store_true')
    p.add_argument('--dataset',type=Path);p.add_argument('--start-index',type=int,default=0);p.add_argument('--stride',type=int,default=1)
    p.add_argument('--frozen-factors',type=Path,default=CAMPAIGN/'factors');args=p.parse_args()
    if args.prepare:prepare(args.out);return
    args.out.mkdir(parents=True,exist_ok=True)
    assert not (args.out/'records.jsonl').exists(),'Preserve existing results; use a fresh shard output'
    rows=json.loads((args.dataset or args.out/'dataset.json').read_text())['development']
    indices=list(range(args.start_index,len(rows),args.stride));assert indices and args.stride>0
    began=time.monotonic();(args.out/Path(__file__).name).write_bytes(Path(__file__).read_bytes())
    assert (args.frozen_factors/'completion.json').exists()
    policy=json.loads((args.frozen_factors/'policy.json').read_text());k=policy['best_k']
    methods=['ar','verified','verified_full','verified_hybrid','draft_only','skip_half','math_boost','math_attenuate','matched_random','high_activation']
    dump(args.out/'design.json',dict(methods=methods,full_w8_control=dict(k=k,source=str(args.frozen_factors),selection='Frozen performance development choice, before any quality outcomes'),
        dataset=str(args.dataset or args.out/'dataset.json'),row_indices=indices,correctness_shard=args.stride>1,
        output='natural EOS or512 token hard cap, cache1024, prompts<=384; quality-budget primary requires correct parsed answer AND natural completion; parsed correctness and all truncations also reported separately',
        r31='Full-target prefill for AR and all verified/approximate decoding controls. draft_only uses compressed autoregressive decode; skip_half commits every second K2 block without verification, so subsequent full-weight calls read approximate historical KV. Explicitly NOT original-target-equivalent.',
        r32='Alter full target in prefill AND decode: layers6/18/29,128 channels each, activation ×1.1 or.9; no gold labels at inference',
        selection='Training uniform768 GSM/non-GSM activation ratio, only channels above global median; random control matches global-activation deciles; high-activation control',
        quality_budget='R31 maximum2 percentage-point accuracy loss. Report conservative paired upper loss bound = Wilson97.5% one-sided U(new errors) - L(repairs); zero observed differences in small N cannot establish zero risk.',
        study='One complete generation per112 development tasks andmethod, deterministic rotated order; latency exploratory, no repeated benchmark speedup claim',
        timing_environment='Unrelated CPU-heavy jobs appeared before this run; see framework_custom_full8/resource_interference.json. Correctness study proceeds, but timing remains descriptive and cannot establish a deployment frontier without matched repeats.',
        limits='Fresh exploratory quality development, numeric last-answer/fraction heuristic plus exact-copy controls. Not an official GSM score or broad ability claim. No final performance holdout opened.'))
    h,sizes=setup_dense();sizes['packed_ffn_bytes']['w100']=install_channels(h,plan('w100',[12288]*5,torch.ones(36,12288)))
    runner=CampaignRunner(h,.75,5,sorted({2,k}),max_cache=1024);runner.quality_full_k=k
    runner.capture('w75',1);runner.capture('w100',1);h.target_variant=None
    dump(args.out/'state_checks.json',check_long_block(h,runner,h.ids(rows[indices[0]]['prompt']),k))
    scores=torch.load(CAMPAIGN/'calibration/scores.pt',map_location='cpu',weights_only=True);domain=scores['by_domain']['uniform768'];global_score=scores['scores']['uniform768']
    masks={};handles=[];gen=torch.Generator().manual_seed(9303232)
    for li in (6,18,29):
        all_score=global_score[li];other=torch.stack([v[li] for k,v in domain.items() if k!='gsm8k']).mean(0)
        ratio=(domain['gsm8k'][li]+all_score.mean()*.05)/(other+all_score.mean()*.05);ratio[all_score<all_score.median()]=-torch.inf
        selected=ratio.argsort(stable=True)[-128:];order=all_score.argsort(stable=True);ranks=torch.empty_like(order);ranks[order]=torch.arange(len(order))
        bins=ranks*10//len(order);control=[]
        for b in range(10):
            count=int((bins[selected]==b).sum());pool=(bins==b).nonzero().flatten();pool=pool[~torch.isin(pool,selected)]
            control.extend(pool[torch.randperm(len(pool),generator=gen)[:count]].tolist())
        masks[li]=dict(math=selected.sort().values,matched_random=torch.tensor(sorted(control)),high_activation=order[-128:].sort().values)
        assert len(control)==128
        device_masks={k:v.cuda() for k,v in masks[li].items()}
        def hook(module,a,_masks=device_masks):
            variant=h.target_variant
            if variant is None:return None
            key='math' if variant.startswith('math_') else variant;value=a[0].clone()
            selected=_masks[key];value[...,selected]*=.9 if variant=='math_attenuate' else 1.1
            return (value,)
        handles.append(h.body.layers[li].mlp.down_proj.register_forward_pre_hook(hook))
    torch.save(masks,args.out/'intervention_masks.pt')
    for name in ('math_boost','math_attenuate','matched_random','high_activation'):
        h.target_variant=name;old=runner.graphs['full',1],runner.outputs['full',1];runner.capture('full',1)
        runner.graphs['target_'+name,1]=runner.graphs['full',1];runner.outputs['target_'+name,1]=runner.outputs['full',1]
        runner.graphs['full',1],runner.outputs['full',1]=old
    h.target_variant=None
    for method in methods:generate(h,runner,h.ids(rows[indices[0]]['prompt']),method,limit=16)
    records=[]
    with (args.out/'records.jsonl').open('w') as stream:
        for completed,i in enumerate(indices):
            row=rows[i]
            ids=h.ids(row['prompt']);assert ids.shape[1]+515<=1024
            order=methods[i%len(methods):]+methods[:i%len(methods)];outputs={}
            for method in order:
                result=generate(h,runner,ids,method);parsed=answer(result['text'],row['kind']);ok=correct(parsed,row['gold'],row['kind'])
                result.update(parsed_answer=parsed,parsed_correct=ok,correct=ok and result['eos'])
                outputs[method]=result
            record=dict(id=row['id'],dataset=row['dataset'],gold=row['gold'],kind=row['kind'],outputs=outputs)
            records.append(record);stream.write(json.dumps(record,ensure_ascii=False)+'\n');stream.flush();print('QUALITY',completed+1,len(indices),'global_index',i,flush=True)
    dump(args.out/'summary.json',summarize_quality(records,methods));dump(args.out/'completion.json',dict(status='complete',seconds=time.monotonic()-began,metadata=metadata(),**sizes))


def summarize_quality(records,methods):
    summary={}
    for method in methods:
        rs=[r['outputs'][method] for r in records];repairs=sum(not r['outputs']['ar']['correct'] and r['outputs'][method]['correct'] for r in records)
        errors=sum(r['outputs']['ar']['correct'] and not r['outputs'][method]['correct'] for r in records);n=len(records)
        upper=0.0 if method=='ar' else float(wilson(errors,n)[1]-wilson(repairs,n)[0])
        summary[method]=dict(n=n,correct=sum(r['correct'] for r in rs),completed_correct=sum(r['correct'] and r['eos'] for r in rs),
            parsed_correct=sum(r['parsed_correct'] for r in rs),
            eos=sum(r['eos'] for r in rs),truncated=sum(r['truncated'] for r in rs),repairs=repairs,new_errors=errors,
            quality_loss=(errors-repairs)/n,conservative_upper_loss95=upper,quality_budget_confirmed=bool(upper<=.02),
            total_seconds=sum(r['total_ms'] for r in rs)/1000,decode_ms_per_token=sum(r['decode_ms'] for r in rs)/max(1,sum(r['d_tokens'] for r in rs)),
            by_domain={d:dict(n=sum(r['dataset']==d for r in records),correct=sum(r['outputs'][method]['correct'] for r in records if r['dataset']==d)) for d in sorted({r['dataset'] for r in records})})
    return summary


if __name__=='__main__':main()
