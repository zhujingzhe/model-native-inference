"""Recoverable CPU-only split construction; historical test/dev never trains."""
import ast
import json
import random
import re
from pathlib import Path
from transformers import AutoTokenizer
from pilot_common import ROOT, SOURCE, PRIOR, INFERENCE, MODEL, SEED, norm, save


def walk(value,tag=''):
    if isinstance(value,dict):
        if isinstance(value.get('prompt'),str):yield value,tag
        else:
            for k,v in value.items():yield from walk(v,tag+'/'+k)
    elif isinstance(value,list):
        for v in value:yield from walk(v,tag)


def key(r):
    dataset=r.get('dataset',r.get('category',''))
    if dataset in ('gsm8k','gsm','math'):dataset='gsm8k'
    elif dataset in ('mbpp','code'):dataset='mbpp'
    else:return None
    sid=str(r.get('source_id',r.get('task_id','')))
    if dataset=='mbpp':
        found=re.search(r'(\d+)$',sid)
        return (dataset,found.group(1)) if found else None
    found=re.search(r'(train|test):(\d+)$',sid)
    return (dataset,':'.join(found.groups())) if found else None


def signature(r):
    definitions={n.name:n for n in ast.parse(r['reference']).body if isinstance(n,ast.FunctionDef)}
    called={n.func.id for t in r['test_list'] for n in ast.walk(ast.parse(t)) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name)}
    names=called&definitions.keys()
    if len(names)!=1:raise ValueError('ambiguous interface')
    node=definitions[next(iter(names))]
    return 'def '+node.name+'('+ast.unparse(node.args)+'):'


def main():
    out=ROOT/'data';assert not out.exists()
    denied_keys=set();denied_text=set();historical_keys=set();historical_text=set();audits=[]
    roots=[PRIOR/'results',INFERENCE/'results',SOURCE/'data']
    for root in roots:
        for path in sorted(root.rglob('*.json')):
            if not any(k in path.name.lower() for k in ('manifest','dataset','prompts','inputs','holdout','reserved','development','split','interface')):continue
            data=json.loads(path.read_text());count=0
            for row,tag in walk(data):
                historical_key=key(row)
                if historical_key:historical_keys.add(historical_key)
                for field in ('prompt','original_prompt'):
                    if field in row:historical_text.add(norm(row[field].split('\n\nUse exactly')[0]))
                labels=(tag+' '+str(row.get('split',''))+' '+str(row.get('id',''))).lower()
                # Unknown/unlabelled historical material is excluded conservatively.
                known_train=bool(re.search(r'(^|[/ :])train([/ :]|$)',labels))
                nontrain=any(s in labels for s in ('test','valid','eval','holdout','heldout')) or any(s in path.name for s in ('holdout','reserved'))
                if nontrain or not known_train:
                    k=key(row)
                    if k:denied_keys.add(k)
                    for field in ('prompt','original_prompt'):
                        if field in row:denied_text.add(norm(row[field].split('\n\nUse exactly')[0]))
                    count+=1
            if count:audits.append(dict(path=str(path),excluded_rows=count))
    raw=INFERENCE/'results/multidata_predictor_20260923/data'
    pools={'math':[],'code':[]}
    for i,line in enumerate((raw/'gsm_train.jsonl').read_text().splitlines()):
        r=json.loads(line);pools['math'].append(dict(dataset='gsm8k',source_id=f'train:{i}',category='math',prompt=r['question'],reference=r['answer']))
    for line in (raw/'mbpp.jsonl').read_text().splitlines():
        r=json.loads(line)
        if r['task_id']<511:continue
        pools['code'].append(dict(dataset='mbpp',source_id=str(r['task_id']),category='code',prompt=r['text'],reference=r['code'],test_list=r['test_list'],test_setup_code=r.get('test_setup_code',''),official_split='validation' if r['task_id']<=600 else 'train'))
    tokenizer=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    result={'train':[],'validation':[]};coverage={}
    for category,pool in pools.items():
        random.Random(SEED+(category=='code')).shuffle(pool)
        available=[];seen=set()
        for r in pool:
            if key(r) in denied_keys or norm(r['prompt']) in denied_text or norm(r['prompt']) in seen:continue
            try:sig=signature(r) if category=='code' else None
            except (ValueError,SyntaxError):continue
            seen.add(norm(r['prompt']))
            prompt=r['prompt']+('\n\nGive your final answer on the last line in the format: Final answer: <answer>.' if category=='math' else '\n\nUse exactly this function signature:\n'+sig+'\n\nReturn only the Python implementation, without explanations or example calls.')
            chat=tokenizer.apply_chat_template([dict(role='user',content=prompt)],tokenize=False,add_generation_prompt=True,enable_thinking=False)
            ids=tokenizer.encode(chat,add_special_tokens=False)
            if len(ids)>384:continue
            available.append(dict(r,original_prompt=r['prompt'],prompt=prompt,input_ids=ids,provided_signature=sig))
        # MBPP train pool for training; official validation for dev when available.
        if category=='code':available.sort(key=lambda r:r['official_split']!='train')
        train=[r for r in available if category!='code' or r['official_split']=='train'][:128]
        train_keys={key(r) for r in train}
        dev=[r for r in available if key(r) not in train_keys and key(r) not in historical_keys and norm(r['original_prompt']) not in historical_text]
        if category=='code':dev.sort(key=lambda r:r['official_split']!='validation')
        coverage[category]=dict(available=len(available),new_dev_available=len(dev))
        assert len(train)==128 and len(dev)>=32,(category,len(train),len(dev))
        for split,chosen in [('train',train),('validation',dev[:32])]:
            for r in chosen:result[split].append(dict(r,id=f'{split}:{category}:{r["source_id"]}',split=split))
        coverage[category].update(train=128,validation=32)
    assert not ({key(r) for r in result['train']} & {key(r) for r in result['validation']})
    save(out/'dataset.json',result)
    save(out/'audit.json',dict(seed=SEED,history=audits,excluded_source_ids=len(denied_keys),excluded_texts=len(denied_text),coverage=coverage,
        prior_training_reuse_allowed=True,unknown_historical_rows_excluded=True,dev_excludes_all_recorded_history=True,final_holdout_created=False,
        label='known math/code labels; non-official subsets',prompts_frozen=True))
    print('DATA',json.dumps(coverage),flush=True)


if __name__=='__main__':main()
