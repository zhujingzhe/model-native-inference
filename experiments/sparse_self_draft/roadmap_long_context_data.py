"""Frozen complete-context development prompts for the long-context branch."""
import json
from pathlib import Path
import random
import zipfile

from transformers import AutoTokenizer
from probe import dump
from roadmap_long_common import CAMPAIGN
from roadmap_long_data import records,normalized,ROOT


def main():
    out=CAMPAIGN/'long_context_dataset.json';assert not out.exists()
    tok=AutoTokenizer.from_pretrained('/data1/hf_models/Qwen3-8B',local_files_only=True)
    sources=json.loads((CAMPAIGN/'sampling.json').read_text())['excluded_manifests']
    known=set();texts=set()
    for source in sources:
        for r in records(json.loads(Path(source['path']).read_text())):
            known.add(str(r['source_id']));texts.add(normalized(r['prompt']))
    path=ROOT/'experiments/dual_gpu_pipeline/results/multidata_predictor_20260923/data/longbench.zip'
    rows=[];available={}
    with zipfile.ZipFile(path) as z:
        for di,d in enumerate(('qasper','hotpotqa','multi_news','multifieldqa_zh')):
            candidates=[json.loads(x) for x in z.read(f'data/{d}.jsonl').splitlines()]
            random.Random(9303214+di).shuffle(candidates);counts={'2k':0,'8k':0}
            for r in candidates:
                if str(r['_id']) in known:continue
                instruction='Summarize the following documents.' if d=='multi_news' else 'Answer the question using the supplied context.'
                prompt=instruction+'\n\nContext:\n'+r['context']+'\n\nQuestion: '+r['input']
                if normalized(prompt) in texts:continue
                chat=tok.apply_chat_template([dict(role='user',content=prompt)],tokenize=False,add_generation_prompt=True,enable_thinking=False)
                ids=tok.encode(chat,add_special_tokens=False);n=len(ids)
                bucket='2k' if 1536<=n<=3072 else '8k' if 6144<=n<=8192 else None
                if bucket is None or counts[bucket]>=2:continue
                rows.append(dict(id=f'longdev:{d}:{r["_id"]}',source_id=r['_id'],dataset=d,bucket=bucket,prompt=prompt,
                    prompt_tokens=n,input_ids=ids,answers=r['answers']));counts[bucket]+=1
            available[d]=counts
    assert len(rows)>=8,available
    dump(out,dict(validation=rows,coverage=available,source=str(path),selection='complete context, no truncation; historical source IDs excluded; development only',
                  lengths=dict(short=[1536,3072],long=[6144,8192])))
    print(available,flush=True)


if __name__=='__main__':main()
