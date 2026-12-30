"""Check historical inputs even when an older schema omitted source_id."""
import json
from common import ROOT, PRIOR, norm, save


def prompt_rows(value):
    if isinstance(value,dict):
        if isinstance(value.get('prompt'),str):yield value
        else:
            for v in value.values():yield from prompt_rows(v)
    elif isinstance(value,list):
        for v in value:yield from prompt_rows(v)


def main():
    old={}
    for root in (PRIOR/'results',ROOT.parents[1]/'experiments/dual_gpu_pipeline/results'):
        for path in sorted(root.rglob('*.json')):
            if not any(s in path.name for s in ('manifest','dataset','prompts','inputs','holdout','reserved')):continue
            for row in prompt_rows(json.loads(path.read_text())):
                text=norm(row['prompt'].split('\n\nContext:\n')[0].split('\n\n输入：\n')[0])
                old.setdefault(text,str(path))
    data=json.loads((ROOT/'data/development.json').read_text())
    data.update(test=json.loads((ROOT/'data/reserved_test.json').read_text())['test'])
    overlap={}
    for split,rows in data.items():
        overlap[split]=[dict(id=r['id'],historical_source=old[norm(r['prompt'].split('\n\nContext:\n')[0])])
            for r in rows if norm(r['prompt'].split('\n\nContext:\n')[0]) in old]
    save(ROOT/'data/overlap_audit.json',dict(historical_prompt_groups=len(old),overlaps=overlap))
    print(json.dumps(overlap,indent=2))


if __name__=='__main__':main()
