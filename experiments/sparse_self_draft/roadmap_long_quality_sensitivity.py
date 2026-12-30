"""Explicit post-hoc answer adjudications; never overwrite frozen primary scores."""
import copy
import json
import re
from pathlib import Path
from probe import dump
from roadmap_long_common import CAMPAIGN
from roadmap_long_quality import summarize_quality
from roadmap_long_quality_analysis import compare


def main():
    out=CAMPAIGN/'quality';rows=[json.loads(s) for s in (out/'records.jsonl').read_text().splitlines()]
    original=copy.deepcopy(rows);methods=list(rows[0]['outputs']);changes=[]
    decisions={
        '635':(['verified','verified_hybrid','matched_random','high_activation'],'\\boxed{4}',
            'Explicit answer4classes; lastnumber10 is the cost threshold in the following explanation.'),
        '830':(['verified','verified_hybrid','matched_random','skip_half'],'1,128',
            'Explicit answer1128minutes; later18.8hours is equivalent, and4weeks describes the question.'),
        '760':([m for m in methods if m!='draft_only'],'\\boxed{16}',
            'Explicit answer16people; following12 is the horse number, not the answer.'),
        '909':(['high_activation'],'\\boxed{38}',
            'Explicit answer38yearsold; following8 is the time horizon.'),
        '301':(['high_activation'],'\\boxed{8}',
            'Explicit answer8sheets; following32 is the page count.')}
    for row in rows:
        key=row['id'].split(':')[-1]
        if row['dataset']!='gsm8k' or key not in decisions:continue
        selected,evidence,reason=decisions[key]
        for method in selected:
            value=row['outputs'][method]
            assert value['eos'] and not value['correct'] and evidence in value['text']
            changes.append(dict(id=row['id'],method=method,gold=row['gold'],original_parsed=value['parsed_answer'],
                original_correct=False,adjudicated_correct=True,reason=reason,evidence=value['text'][-600:]))
            value['parsed_answer']=float(row['gold'].replace(',',''));value['parsed_correct']=True;value['correct']=True
    assert len(changes)==19
    paired={m:{ref:compare(rows,m,ref) for ref in (['ar','matched_random','high_activation'] if m.startswith('math_') else ['ar'])} for m in methods}
    formatting={m:{domain:dict(n=len(sub),integer_only=sum(bool(re.fullmatch(r'[+-]?\d+',r['outputs'][m]['text'].strip())) for r in sub),
        exact_integer_and_eos=sum(r['outputs'][m]['eos'] and r['outputs'][m]['text'].strip()==r['gold'] for r in sub))
        for domain in ('synthetic_math_en','synthetic_math_zh') for sub in [[r for r in rows if r['dataset']==domain]]} for m in methods}
    report=dict(label='Post-hoc manual answer sensitivity, not a replacement for frozen primary',
        scope='Inspected complete numeric outputs scoredwrong and explicit final-answer/lastnumber inconsistencies, plus focal paired changes. Not a blinded independent or exhaustive reasoning-quality annotation.',
        rule='Accept explicit correct final answer despite later explanatory numbers or equivalentunits; retain EOS requirement and every truncation failure. Do not credit an earlier correct intermediate if the finalanswer is wrong.',
        preserved='records.jsonl andsummary.json are unchanged; no generation or intervention selection rerun',
        changed_outputs=changes,summary=summarize_quality(rows,methods),paired_transitions=paired,format_compliance=formatting,
        limitations=['Post-hoc, single-reviewer sensitivity only; primary and sensitivity both reported.',
            'Synthetic arithmetic primary measures numeric answer, not full instruction compliance; every method has0/32 exactinteger-and-EOS correct outputs.',
            'R32 changes completion lengths and answer style; repairs from avoiding512token truncation are not isolated arithmetic-mechanism effects.',
            'All inference timings from correctness shards excluded from speed/frontier claims.'])
    dump(out/'answer_sensitivity.json',report)
    (out/Path(__file__).name).write_bytes(Path(__file__).read_bytes())
    dump(out/'analysis_status.json',dict(manual_audit_complete=True,manual_audit_scope=report['scope'],
        adjudicated_changes=len(changes),primary_unchanged=True,sensitivity='answer_sensitivity.json',
        r31='Both approximate schemes fail2pp quality budget by a wide margin under both scores; no timing expansion.',
        r32='Neither math-specific intervention beats both matchedrandom andhighactivation controls under manual sensitivity; stop this mask/scale recipe.'))
    for m in methods:
        print(m,'primary',sum(r['outputs'][m]['correct'] for r in original),'sensitivity',sum(r['outputs'][m]['correct'] for r in rows),
            'vsAR',paired[m]['ar'])


if __name__=='__main__':main()
