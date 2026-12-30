"""Join paired112-prompt framework natural-EOS checks; preserve frozen scoring."""
import json
from pathlib import Path
import numpy as np
from probe import dump
from roadmap_long_common import CAMPAIGN
from roadmap_long_quality import summarize_quality
from roadmap_long_quality_analysis import compare


def main():
    c=CAMPAIGN;paths={'ar':'framework_quality_native','verified_full':'framework_quality_full8','dflash':'framework_quality_dflash'}
    expected=json.loads((c/'framework_quality_inputs.json').read_text())['development'];raw={}
    for method,name in paths.items():
        path=c/name;assert (path/'completion.json').exists(),name
        rows=[json.loads(s) for s in (path/'records.jsonl').read_text().splitlines()]
        assert [r['id'] for r in rows]==[r['id'] for r in expected]
        assert all(r['correct']==(r['parsed_correct'] and r['eos']) and len(r['tokens'])<=512 for r in rows)
        raw[method]={r['id']:r for r in rows}
    rows=[]
    for row in expected:
        values={m:raw[m][row['id']] for m in paths}
        assert all(v['gold']==row['gold'] and v['kind']==row['kind'] for v in values.values())
        rows.append(dict(id=row['id'],dataset=row['dataset'],gold=row['gold'],kind=row['kind'],outputs=values))
    out=c/'complete_framework_quality';out.mkdir(exist_ok=False)
    (out/Path(__file__).name).write_bytes(Path(__file__).read_bytes())
    with (out/'records.jsonl').open('w') as stream:
        for r in rows:stream.write(json.dumps(r,ensure_ascii=False)+'\n')
    stats=summarize_quality(rows,list(paths));dump(out/'summary.json',stats)
    comparisons={m:{d:compare([r for r in rows if d=='all' or r['dataset']==d],m,'ar') for d in ['all',*sorted({r['dataset'] for r in rows})]} for m in paths}
    dump(out/'paired_transitions.json',comparisons)
    audit=[dict(id=r['id'],gold=r['gold'],kind=r['kind'],dataset=r['dataset'],
        outputs={m:{k:v[k] for k in ('text','parsed_answer','correct','eos','truncated')} for m,v in r['outputs'].items()})
        for r in rows if len({v['correct'] for v in r['outputs'].values()})>1 or any(not v['correct'] for v in r['outputs'].values())]
    dump(out/'parser_audit.json',audit)
    descriptions={}
    for m in paths:
        descriptions[m]={}
        for d in ['all',*sorted({r['dataset'] for r in rows})]:
            rs=[r for r in rows if d=='all' or r['dataset']==d]
            descriptions[m][d]=dict(n=len(rs),
                output_tokens_quantiles={str(q):float(np.quantile([len(r['outputs'][m]['tokens']) for r in rs],q)) for q in (0,.5,.95,1)},
                exact_synthetic_integer_and_eos=sum(r['outputs'][m]['eos'] and r['outputs'][m]['text'].strip()==r['gold'] for r in rs) if d.startswith('synthetic_math') else None,
                P_ms_descriptive=float(np.mean([r['outputs'][m]['prefill_ms'] for r in rs])),
                D_ms_per_token_descriptive=sum(r['outputs'][m]['decode_ms'] for r in rs)/max(1,sum(r['outputs'][m]['d_tokens'] for r in rs)),
                total_ms_per_request_descriptive=float(np.mean([r['outputs'][m]['total_ms'] for r in rs])))
    dump(out/'descriptive_metrics.json',dict(methods=descriptions,timing_evidence=False,
        scope='Single complete generation perprompt/method. Outputlengths differ; timings retained descriptively, not a repeated quality-latency frontier.'))
    dump(out/'analysis_status.json',dict(manual_audit_complete=False,audit_cases=len(audit),primary_unchanged=True,
        scope='Same112 development tasks asprototypequality, actualvLLM backend; no finalperformanceholdout outcomes used.'))
    print({m:dict(correct=s['correct'],eos=s['eos'],repairs=s['repairs'],new_errors=s['new_errors'],upper_loss=s['conservative_upper_loss95']) for m,s in stats.items()})
    print('FRAMEWORK_QUALITY_AUDIT',len(audit))


if __name__=='__main__':main()
