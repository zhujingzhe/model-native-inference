"""Frozen numeric/code scorers, with open-task proxies explicitly not accuracy."""
import argparse
import ast
import builtins
from collections import Counter
import json
import re
from pathlib import Path
import numpy as np
from common import ROOT, CATEGORIES, norm, save
from analyze_results import prefix
from code_sandbox import extract_code, run_code


def number(text):
    fractions=list(re.finditer(r'\\frac\{(-?[0-9.,]+)\}\{(-?[0-9.,]+)\}',text))
    nums=list(re.finditer(r'-?\d[\d,]*(?:\.\d+)?',text))
    if not nums:return None
    if fractions and fractions[-1].start()<=nums[-1].start()<fractions[-1].end():
        try:return float(fractions[-1].group(1).replace(',',''))/float(fractions[-1].group(2).replace(',',''))
        except (ValueError,ZeroDivisionError):return None
    try:return float(nums[-1].group().replace(',',''))
    except ValueError:return None


def word_f1(text,reference):
    a=Counter(re.findall(r'\w+',text.casefold()));b=Counter(re.findall(r'\w+',reference.casefold()))
    return 2*sum((a&b).values())/max(1,sum(a.values())+sum(b.values()))


def adapt_unique_entrypoint(code,tests):
    """Interface-only secondary metric; never search functions by test success."""
    try:
        tree=ast.parse(code)
        definitions=[node.name for node in tree.body if isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef))]
        called={node.func.id for test in tests for node in ast.walk(ast.parse(test))
            if isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id not in dir(builtins)}
    except SyntaxError:return code,None
    if len(called)!=1 or len(definitions)!=1:return code,None
    expected=next(iter(called));actual=definitions[0]
    if expected==actual:return code,None
    return code+f'\n{expected} = {actual}\n',dict(expected=expected,actual=actual)


def main():
    p=argparse.ArgumentParser();p.add_argument('out');a=p.parse_args()
    folder=ROOT/'results'/a.out;assert (folder/'complete.json').exists()
    metadata=json.loads((folder/'metadata.json').read_text());assert metadata['stage']=='quality'
    split=metadata['arguments']['quality_split']
    source_file=Path(metadata['arguments']['quality_inputs']) if metadata['arguments'].get('quality_inputs') else ROOT/'data'/('reserved_test.json' if split=='test' else 'development.json')
    data=json.loads(source_file.read_text())[split]
    data={r['id']:r for r in data}
    rows=[json.loads(line) for line in (folder/'records.jsonl').read_text().splitlines()]
    assert len({r['id'] for r in rows})==len(rows)
    graded=[]
    for row in rows:
        source=data[row['id']];category=row['category'];outputs={}
        reference_check=run_code(source['reference'],source['test_list'],source.get('test_setup_code','')) if category=='code' else None
        for method,value in row['outputs'].items():
            item=dict(eos=value['eos'],truncated=value['truncated'],length=len(value['tokens']),text=value['text'])
            if category=='math':
                parsed=number(value['text']);gold=float(source['reference'].split('####')[-1].strip().replace(',',''))
                item.update(parsed=parsed,gold=gold,correct=bool(value['eos'] and parsed is not None and abs(parsed-gold)<=max(.001,abs(gold)*1e-6)))
            elif category=='code':
                code=extract_code(value['text'])
                checked=run_code(code,source['test_list'],source.get('test_setup_code',''))
                adapted,alias=adapt_unique_entrypoint(code,source['test_list'])
                secondary=run_code(adapted,source['test_list'],source.get('test_setup_code','')) if alias else checked
                item.update(code_check=checked,correct=bool(value['eos'] and checked['passed']) if reference_check['passed'] else None,
                    entrypoint_alias=alias,interface_adjusted_check=secondary,
                    interface_adjusted_correct=bool(value['eos'] and secondary['passed']) if reference_check['passed'] else None)
            else:
                item.update(reference_word_f1=word_f1(value['text'],source['reference']),
                    reference_exact=norm(value['text'])==norm(source['reference']),correct=None)
            item.update(exact_teacher_tokens=value['tokens']==row['outputs']['ar']['tokens'],
                prefix_fraction_vs_teacher=prefix(value['tokens'],row['outputs']['ar']['tokens'])/len(row['outputs']['ar']['tokens']))
            outputs[method]=item
        graded.append(dict(id=row['id'],category=category,reference_check=reference_check,outputs=outputs))
    methods=list(graded[0]['outputs']);summary={}
    for category in ('all',*CATEGORIES):
        subset=[r for r in graded if category=='all' or r['category']==category]
        if not subset:continue
        summary[category]={}
        for method in methods:
            vals=[r['outputs'][method] for r in subset];scored=[r for r in subset if r['outputs'][method]['correct'] is not None]
            comparisons={}
            for ref in ('ar','fullw8','global'):
                comparisons[ref]=dict(repairs=sum(not r['outputs'][ref]['correct'] and r['outputs'][method]['correct'] for r in scored),
                    new_errors=sum(r['outputs'][ref]['correct'] and not r['outputs'][method]['correct'] for r in scored))
            summary[category][method]=dict(n=len(vals),eos=sum(v['eos'] for v in vals),truncated=sum(v['truncated'] for v in vals),
                scored_n=len(scored),correct=sum(r['outputs'][method]['correct'] for r in scored),comparisons=comparisons,
                teacher_exact=sum(v['exact_teacher_tokens'] for v in vals),
                mean_prefix_fraction=float(np.mean([v['prefix_fraction_vs_teacher'] for v in vals])),
                mean_reference_word_f1=float(np.mean([v['reference_word_f1'] for v in vals if 'reference_word_f1' in v])) if any('reference_word_f1' in v for v in vals) else None)
            code_values=[v for v in vals if v.get('interface_adjusted_correct') is not None]
            if code_values:
                summary[category][method].update(interface_adjusted_code_correct=sum(v['interface_adjusted_correct'] for v in code_values),
                    interface_adjusted_code_n=len(code_values),entrypoint_alias_count=sum(v['entrypoint_alias'] is not None for v in code_values))
    save(folder/'quality_summary.json',summary);save(folder/'graded.json',graded)
    save(folder/'quality_limits.json',dict(primary='EOS and last-numeric-answer correctness for math; EOS and isolated unit-test pass for code',
        open_tasks='Unigram reference overlap and teacher fidelity only, NOT accuracy',
        reference_code_failed=[r['id'] for r in graded if r['reference_check'] and not r['reference_check']['passed']],
        code_secondary='Before any quality outputs, added deterministic single-function name alias because some MBPP task texts omit the required name. No body edits or searching candidates by passing tests. Strict original scoring is unchanged.',
        limits='Small per-category N; numeric parser is heuristic, no 2pp noninferiority or strict losslessness claim'))
    review_file=ROOT/'manual_math_review.json'
    review_status=ROOT/'runs/quality_status.json'
    apply_review=(review_file.exists() and review_status.exists() and split=='test' and a.out=='quality'
        and json.loads(review_status.read_text())['started']==json.loads(review_file.read_text())['source_run_started'])
    if apply_review:
        review=json.loads(review_file.read_text());math_rows=[r for r in graded if r['category']=='math']
        assert set(review['answers'])=={r['id'] for r in math_rows}
        reviewed=[]
        for row in math_rows:
            values={}
            for method,item in row['outputs'].items():
                value=review['answers'][row['id']][method]
                ok=bool(item['eos'] and value is not None and abs(value-item['gold'])<=max(.001,abs(item['gold'])*1e-6))
                values[method]=dict(answer=value,correct=ok,primary_correct=item['correct'],eos=item['eos'])
            reviewed.append(dict(id=row['id'],outputs=values))
        totals={method:dict(correct=sum(r['outputs'][method]['correct'] for r in reviewed),n=len(reviewed),
            primary_correct=sum(r['outputs'][method]['primary_correct'] for r in reviewed),
            changed_grade_ids=[r['id'] for r in reviewed if r['outputs'][method]['correct']!=r['outputs'][method]['primary_correct']]) for method in methods}
        save(folder/'manual_math_summary.json',dict(summary=totals,records=reviewed,review_scope=review['scope'],primary_unchanged=True))
    print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
