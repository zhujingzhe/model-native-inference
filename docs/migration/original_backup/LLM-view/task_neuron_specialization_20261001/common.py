"""Read-only access to existing experimental primitives, new artifacts stay here."""
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parent
PRIOR=ROOT.parent/'sparse_draft_probe'
sys.path.insert(0,str(PRIOR))
CATEGORIES=('math','code','classification','summarization','information_extraction','creative_writing')
MODEL='/data1/hf_models/Qwen3-8B'


def save(path,value):
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')


def norm(text):return ' '.join(text.split()).casefold()


def rows_in(value):
    if isinstance(value,dict):
        if isinstance(value.get('prompt'),str):yield value
        else:
            for v in value.values():yield from rows_in(v)
    elif isinstance(value,list):
        for v in value:yield from rows_in(v)
