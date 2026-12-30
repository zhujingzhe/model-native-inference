"""Compare completed64-token framework runs with matching native controls."""
import argparse
import json
from pathlib import Path
import numpy as np
from probe import dump
from roadmap_long_common import CAMPAIGN
from runtime_analyze import paired_summary


def pair(records,baseline,c,field):
    current={};old={}
    for source,dest in ((records,current),(baseline,old)):
        for r in source:
            if r['concurrency']==c:dest.setdefault(r['id'],[]).append(r)
    assert set(current)==set(old)
    rows=[]
    for key,vs in current.items():
        bs=old[key];vs=sorted(vs,key=lambda v:v['repeat']);bs=sorted(bs,key=lambda v:v['repeat'])
        rows.append(dict(id=key,dataset=vs[0]['dataset'],d_tokens=vs[0]['d_tokens'] if field=='decode_ms' else len(vs[0]['tokens']),
            baseline_ms=float(np.median([r[field] for r in bs])),spec_ms=float(np.median([r[field] for r in vs])),
            equal=all(a['tokens']==b['tokens'] for a,b in zip(vs,bs)),
            baseline_repeat_stable=all(r['tokens']==bs[0]['tokens'] for r in bs),spec_repeat_stable=all(r['tokens']==vs[0]['tokens'] for r in vs)))
    result=paired_summary(rows)
    if c>1:
        result['speedup_ci95']=None
        result['uncertainty']='Descriptive only: requests in a synchronized wave are correlated; no independent-prompt confidence interval claimed.'
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=CAMPAIGN/'framework_analysis');args=p.parse_args();args.out.mkdir(exist_ok=True)
    (args.out/Path(__file__).name).write_bytes(Path(__file__).read_bytes());runs={};excluded=[]
    for path in sorted(CAMPAIGN.glob('framework_*')):
        if not path.is_dir() or path==args.out or path.name=='framework_numerical_audit':continue
        if not (path/'completion.json').exists():
            reason=json.loads((path/'resource_interference.json').read_text())['reason'] if (path/'resource_interference.json').exists() else 'incomplete/failed; not timing evidence'
            excluded.append(dict(path=str(path),reason=reason));continue
        design=json.loads((path/'design.json').read_text())
        if design['tokens']!=64 or design.get('split','validation')!='validation' or design.get('logprobs_count',0):continue
        if 'legacy_runner' not in design:
            assert path.name=='framework_native_v3','Unknown historical runner; do not silently guess'
            design=dict(design,legacy_runner=False,runner_provenance='Historical native_v3 used installed defaultV2; prior script had nolegacy override.')
        runs[path.name]=dict(design=design,summary=json.loads((path/'summary.json').read_text()),records=json.loads((path/'records.json').read_text()))
    controls={(False,1,1):'framework_native_v3',(True,1,1):'framework_native_legacy',
        (False,2,1):'framework_native_tp2',(True,2,1):'framework_native_tp2_legacy',(False,1,2):'framework_native_dp2'}
    report={}
    for name,run in runs.items():
        d=run['design'];key=(d['legacy_runner'],d['tp'],d.get('dp',1));epoch=d.get('evaluation_epoch','initial')
        active_controls=dict(controls)
        if epoch=='post_resource_event':
            active_controls.update({(False,1,1):'framework_native_v2_post',(True,1,1):'framework_native_legacy_post'})
        control=active_controls.get(key)
        result=dict(mode=d['mode'],tp=d['tp'],dp=d.get('dp',1),runner='legacy' if d['legacy_runner'] else 'v2',native_control=control,
            evaluation_epoch=epoch,
            actual_resource_gpu_count=d['tp']*d.get('dp',1),summary=run['summary'])
        if control in runs:
            ref=runs[control];matched={}
            for c in set(run['summary'])&set(ref['summary']):
                matched[c]=dict(D=pair(run['records'],ref['records'],int(c),'decode_ms'),
                    total=pair(run['records'],ref['records'],int(c),'total_ms'),
                    throughput_ratio=run['summary'][c]['tokens_per_second']/ref['summary'][c]['tokens_per_second'])
            result['matched_native']=matched
        default=active_controls.get((False,d['tp'],d.get('dp',1)))
        if default in runs:
            ref=runs[default]
            result['default_native_control']=default
            result['vs_default_native']={c:dict(D=pair(run['records'],ref['records'],int(c),'decode_ms'),
                total=pair(run['records'],ref['records'],int(c),'total_ms'),
                throughput_ratio=run['summary'][c]['tokens_per_second']/ref['summary'][c]['tokens_per_second'])
                for c in set(run['summary'])&set(ref['summary'])}
        if (CAMPAIGN/name/'proposer_status.json').exists():result['proposer_status']=json.loads((CAMPAIGN/name/'proposer_status.json').read_text())
        if d['mode']!='native':
            gates={}
            for reference in ('matched_native','vs_default_native'):
                comparison=result.get(reference,{}).get('1',{})
                gates[reference]={field:bool(comparison[field]['latency_reduction']>=.02 and comparison[field]['speedup_ci95'][0]>1)
                    if field in comparison else None for field in ('D','total')}
            result['c1_extension_gate']=dict(checks=gates,passed=all(value is True for group in gates.values() for value in group.values()),
                rule='>=2% lower D AND total, pairedCI>1 against both matching native runner anddefaultV2 atsameGPUcount; independentprocess repeat still required before finaltest.')
        report[name]=result
    dump(args.out/'comparisons.json',dict(runs=report,excluded=excluded,
        protocol='Per-prompt median over3 repetitions. C1 uses domain-stratified paired bootstrap; concurrency>1 is descriptive because requests share waves. Reports D andtotal since draft work can shift intoTTFT. Throughput uses synchronized wave makespan. No HTTP/Poisson/production SLA claim.',
        limits='Different runner versions andTP/DP resources are kept explicit; no claim that batch numerical trajectories are bitwise identical. Wave workload contains variable prompt lengths but fixed64 output; long heterogeneous arrivals are not covered.'))
    for name,row in report.items():
        result=row.get('matched_native',{}).get('1',{})
        print(name,'C1_D',row['summary'].get('1',{}).get('d_ms_per_token'),'D_ratio',result.get('D',{}).get('speedup'),'total_ratio',result.get('total',{}).get('speedup'))


if __name__=='__main__':main()
