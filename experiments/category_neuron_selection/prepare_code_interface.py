"""Supplementary API-explicit quality test; signatures only, never solution bodies."""
import ast
import json
from transformers import AutoTokenizer
from common import ROOT, MODEL, save


def signature(reference,tests):
    definitions={n.name:n for n in ast.parse(reference).body if isinstance(n,ast.FunctionDef)}
    called={n.func.id for t in tests for n in ast.walk(ast.parse(t)) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name)}
    entry=called&set(definitions);assert len(entry)==1,entry
    node=definitions[next(iter(entry))]
    return 'def '+node.name+'('+ast.unparse(node.args)+'):'


def main():
    dest=ROOT/'data/code_interface_supplement.json';assert not dest.exists()
    tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    rows=[]
    for r in json.loads((ROOT/'data/reserved_test.json').read_text())['test']:
        if r['category']!='code':continue
        sig=signature(r['reference'],r['test_list'])
        prompt=r['prompt']+'\n\nUse exactly this function signature:\n'+sig+'\n\nReturn only the Python implementation, without explanations or example calls.'
        text=tok.apply_chat_template([dict(role='user',content=prompt)],tokenize=False,add_generation_prompt=True,enable_thinking=False)
        ids=tok.encode(text,add_special_tokens=False);assert len(ids)+512+9<=1024
        rows.append(dict(r,original_prompt=r['prompt'],prompt=prompt,input_ids=ids,provided_signature=sig))
    assert len(rows)==16
    save(dest,dict(test=rows,scope='Supplementary quality check on the same16 code topics, AFTER original evaluation exposed interface ambiguity; NOT a fresh independent holdout',
        model_input='Original question + exact function signature + code-only instruction. No solution body or unit-test expected values.',
        masks_or_width_retuned=False,primary_original_results_preserved=True))
    print('API_EXPLICIT_CODE',len(rows),[r['provided_signature'] for r in rows])


if __name__=='__main__':main()
