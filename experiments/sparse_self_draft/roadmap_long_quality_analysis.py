"""Paired complete-answer transitions and auditable parser disagreement export."""
import argparse
import json
from pathlib import Path
import numpy as np
from probe import dump
from roadmap_long_common import CAMPAIGN
from roadmap_long_quality import wilson


def compare(rows,method,ref):
    counts={key:0 for key in ('correct_correct','wrong_correct','correct_wrong','wrong_wrong')}
    for row in rows:
        a=row['outputs'][ref]['correct'];b=row['outputs'][method]['correct']
        counts[('correct' if a else 'wrong')+'_'+('correct' if b else 'wrong')]+=1
    n=len(rows);repairs=counts['wrong_correct'];errors=counts['correct_wrong']
    return dict(n=n,**counts,net_repair=(repairs-errors)/n,
        conservative_net_repair_ci95=[wilson(repairs,n)[0]-wilson(errors,n)[1],wilson(repairs,n)[1]-wilson(errors,n)[0]],
        caution='Conservative paired marginal Wilson bounds, not multiplicity-adjusted; developmental comparison')


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=CAMPAIGN/'quality');args=p.parse_args()
    rows=[json.loads(s) for s in (args.out/'records.jsonl').read_text().splitlines()];assert len(rows)==112
    (args.out/Path(__file__).name).write_bytes(Path(__file__).read_bytes())
    methods=list(rows[0]['outputs']);report={};audit=[]
    for method in methods:
        refs=['ar'] if method!='math_boost' and method!='math_attenuate' else ['ar','matched_random','high_activation']
        report[method]={ref:{domain:compare([r for r in rows if domain=='all' or r['dataset']==domain],method,ref)
            for domain in ['all',*sorted({r['dataset'] for r in rows})]} for ref in refs}
    for row in rows:
        parsed={m:(o['parsed_answer'],o['correct'],o['truncated']) for m,o in row['outputs'].items()}
        if len({json.dumps(value,ensure_ascii=False) for value in parsed.values()})>1 or any(o['truncated'] for o in row['outputs'].values()):
            audit.append(dict(id=row['id'],dataset=row['dataset'],gold=row['gold'],kind=row['kind'],
                outputs={m:dict(text=o['text'],parsed_answer=o['parsed_answer'],correct=o['correct'],parsed_correct=o['parsed_correct'],truncated=o['truncated']) for m,o in row['outputs'].items()}))
    dump(args.out/'paired_transitions.json',report);dump(args.out/'parser_audit.json',audit)
    dump(args.out/'analysis_status.json',dict(audit_cases=len(audit),manual_audit_complete=False,
        primary='Correct parsed answer AND EOS completion; truncation never counted as a completed correct task',
        scope='112 development tasks, including64GSM/32synthetic arithmetic/16exact copy. Does not establish broad capability or a2pp quality bound by observing zero errors in smallN.'))
    print('QUALITY_ANALYSIS_AUDIT',len(audit))


if __name__=='__main__':main()
