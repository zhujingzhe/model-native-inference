"""Freeze fresh prompts, excluding every previous local experiment manifest."""
import argparse
import json
from pathlib import Path
import random

from transformers import AutoTokenizer

from probe import DATASETS, MANIFEST, dump


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--validation-from',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    assert not args.out.exists()
    root=Path(__file__).parent
    keys,texts=set(),set()
    sources=sorted((root/'results').glob('*/dataset.json'))
    for path in sources:
        for rows in json.loads(path.read_text()).values():
            for row in rows:
                keys.add((row['dataset'],row['source_id']))
                texts.add(' '.join(row['prompt'].split()).casefold())
    tokenizers=[AutoTokenizer.from_pretrained(p,local_files_only=True) for p in (
        '/data1/hf_models/Qwen3-8B','/data1/hf_models/Qwen3-30B-A3B-Instruct-2507')]
    def allowed(prompt):
        for tokenizer in tokenizers:
            chat=tokenizer.apply_chat_template([dict(role='user',content=prompt)],tokenize=False,
                add_generation_prompt=True,enable_thinking=False)
            if len(tokenizer.encode(chat,add_special_tokens=False))>384:
                return False
        return True
    candidates=json.loads(MANIFEST.read_text())['test']
    chosen=[]
    for di,dataset in enumerate(DATASETS):
        pool=[r for r in candidates if r['dataset']==dataset]
        random.Random(2026092931+di).shuffle(pool)
        selected=[]
        for row in pool:
            key=(row['dataset'],row['source_id']);text=' '.join(row['prompt'].split()).casefold()
            if key in keys or text in texts or not allowed(row['prompt']):
                continue
            selected.append(dict(row,id=f'test:{dataset}:{row["source_id"]}',split='test'))
            keys.add(key);texts.add(text)
            if len(selected)==8:
                break
        assert len(selected)==8,(dataset,len(selected))
        chosen.extend(selected)
    validation=json.loads(args.validation_from.read_text())['validation']
    args.out.parent.mkdir(parents=True,exist_ok=True)
    dump(args.out,dict(validation=validation,test=chosen))
    dump(args.out.with_suffix('.sampling.json'),dict(seed=2026092931,excluded_manifests=[str(s) for s in sources],
        test_prompts=len(chosen),validation_reused=True,note='Configuration must already be frozen; do not select on this test.'))
    print(args.out, len(chosen),flush=True)


if __name__=='__main__':
    main()
