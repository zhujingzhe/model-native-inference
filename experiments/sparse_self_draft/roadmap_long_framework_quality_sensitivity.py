"""Seven explicit framework answer-parser adjudications, primary unchanged."""
import copy
import json
from pathlib import Path
from probe import dump
from roadmap_long_common import CAMPAIGN
from roadmap_long_quality import summarize_quality
from roadmap_long_quality_analysis import compare


def main():
    out=CAMPAIGN/'complete_framework_quality'
    rows=[json.loads(s) for s in (out/'records.jsonl').read_text().splitlines()];primary=copy.deepcopy(rows);changes=[]
    decisions={'830':(['ar','verified_full'],'1,128','Explicit1128minutes; later18.8hours is equivalent.'),
        '760':(['ar','verified_full','dflash'],'\\boxed{16}','Explicit16people; following12 is a horse number.'),
        '301':(['verified_full','dflash'],'\\boxed{8}','Explicit8sheets; following32 is a page count.')}
    for row in rows:
        if row['dataset']!='gsm8k' or row['id'].split(':')[-1] not in decisions:continue
        methods,evidence,reason=decisions[row['id'].split(':')[-1]]
        for method in methods:
            value=row['outputs'][method];assert value['eos'] and not value['correct'] and evidence in value['text']
            changes.append(dict(id=row['id'],method=method,gold=row['gold'],original_parsed=value['parsed_answer'],
                original_correct=False,adjudicated_correct=True,reason=reason,evidence=value['text'][-600:]))
            value['parsed_answer']=float(row['gold']);value['parsed_correct']=True;value['correct']=True
    assert len(changes)==7
    methods=['ar','verified_full','dflash'];paired={m:compare(rows,m,'ar') for m in methods}
    eos_checks={m:all(v['eos']==bool(v['tokens'] and v['tokens'][-1] in (151645,151643)) for r in rows for v in [r['outputs'][m]]) for m in methods}
    assert all(eos_checks.values())
    report=dict(label='Post-hoc explicit answer-parser sensitivity; primary unchanged',changed_outputs=changes,
        scope='Reviewed the9-case audit union of primary errors/paired changes, including truncations and all actual finalanswers in changed cases. Not blinded or an exhaustive reasoning audit.',
        summary=summarize_quality(rows,methods),paired_transitions=paired,eos_token_consistency=eos_checks,
        limitations=['112development tasks; no strictlossless or2ppnoninferiority claim.',
            'DFlash repairs3/newerrors2 underadjudication; one repairavoids512cap, arithmeticrepair changes answerstyle.',
            'Single-run natural-EOS timing descriptive, not the3-repeat fixed64 performance result.'])
    dump(out/'answer_sensitivity.json',report);(out/Path(__file__).name).write_bytes(Path(__file__).read_bytes())
    dump(out/'analysis_status.json',dict(manual_audit_complete=True,scope=report['scope'],primary_unchanged=True,changed_outputs=7,
        eos_token_consistency=eos_checks,quality_equivalence_proven=False))
    dump(out/'completion.json',dict(status='complete',prompts=112,methods=methods,timing_evidence=False,primary_unchanged=True))
    for m in methods:print(m,'primary',sum(r['outputs'][m]['correct'] for r in primary),'sensitivity',report['summary'][m]['correct'],paired[m])


if __name__=='__main__':main()
