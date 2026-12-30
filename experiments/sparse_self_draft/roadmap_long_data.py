"""Freeze campaign development/reserved test data from cached raw sources."""
import json
from pathlib import Path
import random

from transformers import AutoTokenizer

from probe import DATASETS, dump


ROOT=Path(__file__).resolve().parents[2]
OUT=Path('results/longrun_20260930')


def records(value):
    if isinstance(value,dict):
        if all(k in value for k in ('dataset','source_id','prompt')):
            yield value
        else:
            for item in value.values():yield from records(item)
    elif isinstance(value,list):
        for item in value:yield from records(item)


def normalized(text):return ' '.join(text.split()).casefold()


def main():
    OUT.mkdir(exist_ok=False)
    proot=Path('results');vroot=ROOT/'experiments/dual_gpu_pipeline/results'
    files=sorted(set(p for root in (proot,vroot) for p in root.rglob('*.json')
                     if any(s in p.name for s in ('manifest','dataset','prompts')) and OUT not in p.parents))
    keys,texts,groups=set(),set(),set()
    def reserve(r):
        keys.add((r['dataset'].replace('dolly_long_en','dolly'),str(r['source_id'])))
        texts.add(normalized(r['prompt']))
        groups.add(normalized(r['prompt'].split('\n\nContext:\n')[0].split('\n\n输入：\n')[0]))
    sources=[]
    for p in files:
        rows=list(records(json.loads(p.read_text())))
        for row in rows:reserve(row)
        if rows:sources.append(dict(path=str(p),rows=len(rows)))
    raw=vroot/'multidata_predictor_20260923/data'
    read=lambda name:[json.loads(x) for x in (raw/name).read_text().splitlines()]
    pools={d:[] for d in DATASETS}
    for part in ('train','test'):
        for i,r in enumerate(read(f'gsm_{part}.jsonl')):
            pools['gsm8k'].append(dict(dataset='gsm8k',source_id=f'{part}:{i}',prompt=r['question'],official_split=part))
    for r in read('mbpp.jsonl'):
        if 11<=r['task_id']<=510:
            pools['mbpp'].append(dict(dataset='mbpp',source_id=str(r['task_id']),prompt=r['text'],official_split='test'))
    for i,r in enumerate(read('dolly.jsonl')):
        pools['dolly'].append(dict(dataset='dolly',source_id=str(i),prompt=r['instruction']+('\n\nContext:\n'+r['context'] if r['context'].strip() else ''),official_split='train'))
    for i,r in enumerate(json.loads((vroot/'mixed_predictor_20260923/data/alpaca_zh.json').read_text())):
        pools['alpaca_zh'].append(dict(dataset='alpaca_zh',source_id=str(i),prompt=r['instruction']+('\n\n输入：\n'+r['input'] if r.get('input','').strip() else ''),official_split='train'))
    tok=AutoTokenizer.from_pretrained('/data1/hf_models/Qwen3-8B',local_files_only=True)
    def allowed(r):
        group=normalized(r['prompt'].split('\n\nContext:\n')[0].split('\n\n输入：\n')[0])
        if (r['dataset'],str(r['source_id'])) in keys or normalized(r['prompt']) in texts or group in groups:return False
        chat=tok.apply_chat_template([dict(role='user',content=r['prompt'])],tokenize=False,add_generation_prompt=True,enable_thinking=False)
        n=len(tok.encode(chat,add_special_tokens=False))
        r['prompt_tokens']=n
        return n<=384
    result={};coverage={}
    for si,(split,count) in enumerate([('validation',8),('test',32)]):
        result[split]=[]
        for di,d in enumerate(DATASETS):
            pool=[r for r in pools[d] if d!='gsm8k' or r['official_split']==('train' if split=='validation' else 'test')]
            random.Random(93032000+si*100+di).shuffle(pool)
            chosen=[]
            for r in pool:
                if not allowed(r):continue
                row=dict(r,id=f'{split}:{d}:{r["source_id"]}',split=split)
                chosen.append(row);reserve(row)
                if len(chosen)==count:break
            assert len(chosen)==count,(split,d,len(chosen))
            result[split].extend(chosen);coverage[f'{split}:{d}']=len(chosen)
    train=json.loads(Path('results/neuron_calibration/dataset.json').read_text())['train']
    dump(OUT/'dataset.json',dict(train=train,validation=result['validation']))
    dump(OUT/'reserved_holdout.json',dict(test=result['test']))
    dump(OUT/'sampling.json',dict(excluded_manifests=sources,coverage=coverage,seed=93032000,
        note='Cached raw data. Historical P/V manifests excluded by source ID, normalized prompt and instruction group. Train deliberately reused. MBPP official test contributes disjoint campaign development and test subsets; no official benchmark claim. Reserved test must not be evaluated before candidate freeze.'))
    print(json.dumps(coverage),flush=True)


if __name__=='__main__':main()
