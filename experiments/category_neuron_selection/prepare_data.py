"""New category-balanced calibration/development/held-out data; no GPU."""
from collections import Counter
import argparse
import json
from pathlib import Path
import random

from transformers import AutoTokenizer

from common import ROOT,PRIOR,CATEGORIES,MODEL,save,norm,rows_in


def main():
    p=argparse.ArgumentParser();p.add_argument('--refresh-test',action='store_true');args=p.parse_args()
    out=ROOT/'data'
    assert args.refresh_test or not out.exists(),out
    if args.refresh_test:assert not (ROOT/'frozen.json').exists(),'Cannot resample after freeze'
    oldroots=(PRIOR/'results',ROOT.parents[1]/'experiments/dual_gpu_pipeline/results')
    keys,texts,groups=set(),set(),set();sources=[]
    def reserve(r):
        source=r.get('dataset','unknown').replace('dolly_long_en','dolly')
        if 'source_id' in r:keys.add((source,str(r['source_id'])))
        texts.add(norm(r['prompt']))
        groups.add(norm(r['prompt'].split('\n\nContext:\n')[0].split('\n\n输入：\n')[0]))
    for root in oldroots:
        for path in sorted(root.rglob('*.json')):
            if not any(s in path.name for s in ('manifest','dataset','prompts','inputs','holdout','reserved')):continue
            rs=list(rows_in(json.loads(path.read_text())))
            for r in rs:reserve(r)
            if rs:sources.append(dict(path=str(path),rows=len(rs)))
    raw=oldroots[1]/'multidata_predictor_20260923/data'
    read=lambda file:[json.loads(line) for line in (raw/file).read_text().splitlines()]
    pools={c:[] for c in CATEGORIES}
    for split in ('train','test'):
        for i,r in enumerate(read(f'gsm_{split}.jsonl')):
            pools['math'].append(dict(dataset='gsm8k',source_id=f'{split}:{i}',category='math',prompt=r['question'],reference=r['answer'],official_split=split))
    for r in read('mbpp.jsonl'):
        sid=r['task_id'];official='test' if 11<=sid<=510 else 'validation' if 511<=sid<=600 else 'train' if sid>=601 else 'prompt'
        if official=='prompt':continue
        pools['code'].append(dict(dataset='mbpp',source_id=str(sid),category='code',prompt=r['text'],reference=r['code'],
            official_split=official,test_setup_code=r.get('test_setup_code',''),test_list=r['test_list']))
    for i,r in enumerate(read('dolly.jsonl')):
        if r['category'] not in pools:continue
        pools[r['category']].append(dict(dataset='dolly',source_id=str(i),category=r['category'],
            prompt=r['instruction']+('\n\nContext:\n'+r['context'] if r['context'].strip() else ''),reference=r['response'],official_split='train'))
    tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    selections={};coverage={}
    for si,(split,count) in enumerate((('train',16),('validation',8),('test',16))):
        if args.refresh_test and split!='test':
            selections[split]=json.loads((out/'development.json').read_text())[split]
            for row in selections[split]:reserve(row)
            for cat in CATEGORIES:
                chosen=[r for r in selections[split] if r['category']==cat]
                coverage[f'{split}:{cat}']=dict(count=len(chosen),official_sources=dict(Counter(r['official_split'] for r in chosen)))
            continue
        selections[split]=[]
        for ci,cat in enumerate(CATEGORIES):
            pool=list(pools[cat]);random.Random(2026100100+100*si+ci).shuffle(pool)
            if cat=='math':pool=[r for r in pool if r['official_split']==('test' if split=='test' else 'train')]
            if cat=='code':
                preferred='train' if split=='train' else 'validation' if split=='validation' else 'test'
                pool.sort(key=lambda r:r['official_split']!=preferred)
            chosen=[]
            for r in pool:
                group=norm(r['prompt'].split('\n\nContext:\n')[0])
                if (r['dataset'],r['source_id']) in keys or norm(r['prompt']) in texts or group in groups:continue
                chat=tok.apply_chat_template([dict(role='user',content=r['prompt'])],tokenize=False,add_generation_prompt=True,enable_thinking=False)
                ids=tok.encode(chat,add_special_tokens=False)
                if not 8<=len(ids)<=384:continue
                row=dict(r,id=f'{split}:{cat}:{r["source_id"]}',split=split,input_ids=ids)
                chosen.append(row);reserve(row)
                if len(chosen)==count:break
            assert len(chosen)==count,(split,cat,len(chosen))
            selections[split]+=chosen;coverage[f'{split}:{cat}']=dict(count=len(chosen),official_sources=dict(Counter(r['official_split'] for r in chosen)))
    if args.refresh_test:
        previous=json.loads((out/'reserved_test.json').read_text())
        save(out/'reserved_test_before_overlap_audit.json',previous)
        before={r['id'] for r in previous['test']};after={r['id'] for r in selections['test']}
        save(out/'sampling_amendment.json',dict(reason='Historical reserved_holdout schema omitted by initial filename filter; corrected before policy freeze and any test generation',
            removed=sorted(before-after),added=sorted(after-before),train_validation_unchanged=True))
    else:save(out/'development.json',{s:selections[s] for s in ('train','validation')})
    save(out/'reserved_test.json',dict(test=selections['test'],warning='No model evaluation before policy freeze'))
    save(out/'sampling.json',dict(seed=2026100100,excluded=sources,coverage=coverage,
        prompt_equal_weight=True,language='English',category_label='dataset-provided task labels, assumed known; no classifier'))
    print(json.dumps(coverage,indent=2))


if __name__=='__main__':main()
