"""First-divergence logprob audit, separate from all latency evidence."""
import json
from pathlib import Path


P=Path('results/longrun_20260930')


def main():
    names={'native':'framework_audit_native','off':'framework_audit_off'}
    original={'native':'framework_native_legacy','off':'framework_custom_off'}
    observed={};reference={};stability={}
    for name,folder in names.items():
        path=P/folder;assert (path/'completion.json').exists()
        rs=json.loads((path/'records.json').read_text());assert all('top_logprobs' in r for r in rs)
        observed[name]={r['id']:r for r in rs};assert len(rs)==10
        rs=json.loads((P/original[name]/'records.json').read_text());reference[name]={r['id']:r for r in rs if r['concurrency']==1 and r['repeat']==0}
        stability[name]={key:r['tokens']==reference[name][key]['tokens'] for key,r in observed[name].items()}
    cases=[]
    for key,a in observed['native'].items():
        b=observed['off'][key];position=next((i for i,(x,y) in enumerate(zip(a['tokens'],b['tokens'])) if x!=y),None)
        case=dict(id=key,position=position,instrumentation_preserved_original={name:stability[name][key] for name in names})
        if position is not None:
            candidates=[str(a['tokens'][position]),str(b['tokens'][position])];detail={}
            for name,r in [('native',a),('off',b)]:
                probs=r['top_logprobs'][position];values=sorted([v['logprob'] for v in probs.values()],reverse=True)
                detail[name]=dict(chosen=r['tokens'][position],top_logprobs=probs,top_two_gap=values[0]-values[1],
                    both_candidates_present=all(c in probs for c in candidates),
                    candidate_gap=abs(probs[candidates[0]]['logprob']-probs[candidates[1]]['logprob']) if all(c in probs for c in candidates) else None,
                    selected_logprob_gap=values[0]-probs[str(r['tokens'][position])]['logprob'])
            case.update(detail=detail,tie_either=any(v['top_two_gap']<=1.e-6 for v in detail.values()),
                tied_differing_candidates_either=any(v['candidate_gap'] is not None and v['candidate_gap']<=1.e-6 for v in detail.values()))
        cases.append(case)
    report=dict(cases=cases,prompts=10,instrumentation_unchanged={name:sum(v.values()) for name,v in stability.items()},
        logged_divergent=sum(r['position'] is not None for r in cases),
        top2_tie_either=sum(r.get('tie_either',False) for r in cases),tied_differing_candidates_either=sum(r.get('tied_differing_candidates_either',False) for r in cases),
        limits='Diagnostic top2 logprobs may change execution. Only unchanged trajectories directly attribute previously observed cases. Ties support a numerical explanation but do not prove all framework differences harmless, mathematical exactness, or equal answer quality. All timings excluded.')
    out=P/'framework_numerical_audit';out.mkdir(exist_ok=True)
    (out/Path(__file__).name).write_bytes(Path(__file__).read_bytes());(out/'analysis.json').write_text(json.dumps(report,indent=2)+'\n')
    print({k:v for k,v in report.items() if k!='cases'})


if __name__=='__main__':main()
