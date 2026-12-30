"""R20 critical-path reanalysis and R23 historical resource reference."""
from collections import Counter
import json
from pathlib import Path
import statistics


SOURCE=Path('/data1/workspace/jingzhe/LLM/LLM-Inference/experiments/dual_gpu_pipeline/results/vllm_migration_20260926')
OUT=Path('results/longrun_20260930/pipeline')


def analyze(path):
    trace=json.loads(path.read_text())
    cpu=sorted((r for r in trace['traceEvents'] if r.get('cat')=='user_annotation' and r['name'].startswith('migration/')),key=lambda r:r['ts'])
    gpu={r['args']['External id']:r for r in trace['traceEvents'] if r.get('cat')=='gpu_user_annotation' and r['name'].startswith('migration/')}
    rows=[]
    for i,event in enumerate(cpu):
        if event['name']!='migration/probe':continue
        back=next(r for r in reversed(cpu[:i]) if r['name']=='migration/back')
        prefix=cpu[i+1];following=cpu[i+2]
        assert prefix['name'] in ('migration/full','migration/partial')
        branch='reject' if following['name']=='migration/full' else 'accept'
        b,p=gpu[back['args']['External id']],gpu[prefix['args']['External id']]
        confirmed=p if following['name']=='migration/back' else gpu[following['args']['External id']]
        next_back=next((r for r in cpu[i+2:] if r['name']=='migration/back'),None)
        row=dict(branch=branch,prefix_ms=p['dur']/1000,
            front_work_ms=(p['dur']+(0 if confirmed is p else confirmed['dur']))/1000,
            confirmed_front_end_after_back_ms=(confirmed['ts']+confirmed['dur']-b['ts']-b['dur'])/1000,
            post_prefix_idle_ms=None if confirmed is p else (confirmed['ts']-p['ts']-p['dur'])/1000,
            next_back_interval_ms=None if next_back is None else (gpu[next_back['args']['External id']]['ts']-b['ts'])/1000)
        rows.append(row)
    summary={}
    for branch in ('all','accept','reject'):
        rs=[r for r in rows if branch=='all' or r['branch']==branch]
        summary[branch]=dict(count=len(rs))
        for key in rows[0]:
            values=[r[key] for r in rs if key!='branch' and r[key] is not None]
            if values:summary[branch][key]=dict(mean=statistics.mean(values),median=statistics.median(values))
    return dict(source=str(path),timing_valid=False,summary=summary,rows=rows)


def main():
    OUT.mkdir(exist_ok=False)
    a=analyze(SOURCE/'execution_c18_v2_trace.json');b=analyze(SOURCE/'execution_c16_trace.json')
    branches_equal=[r['branch'] for r in a['rows']]==[r['branch'] for r in b['rows']]
    delta={}
    for branch in ('all','accept','reject'):
        delta[branch]={key:b['summary'][branch][key]['mean']-a['summary'][branch][key]['mean']
                       for key in a['summary'][branch] if isinstance(a['summary'][branch][key],dict) and key in b['summary'][branch]}
    timings={}
    for name,file,gpus in [('tp1','native_tp1_test32x128.json',1),('tp2','native_tp2_independent_test32x128.json',2),('pipeline','pipeline_final_test32x128.json',2)]:
        data=json.loads((SOURCE/file).read_text());rows=data['records']
        seconds=sum(r['decode_seconds'] for r in rows);tokens=sum(r['decode_tokens'] for r in rows)
        timings[name]=dict(source=str(SOURCE/file),gpus=gpus,ms_per_token=seconds/tokens*1000,
            gpu_seconds_per_token=seconds*gpus/tokens,decode_tokens_per_gpu_second=tokens/(seconds*gpus),
            records=len(rows),prompts=len({(r['dataset'],r['source_id']) for r in rows}))
    result=dict(r20=dict(c18=a,c16=b,branch_sequence_equal=branches_equal,c16_minus_c18_ms=delta,
        interpretation='Instrumented existing trace, diagnostic only. Prefix GPU work saved is distinct from time until confirmed front work is ready. No new speedup claim. Existing uninstrumented C18/C17/C16 comparison remains the deployment evidence.'),
        r23=dict(historical_references=timings,pipeline_latency_reduction_needed_to_match_tp2=1-timings['tp2']['ms_per_token']/timings['pipeline']['ms_per_token'],
        note='Historical same-workload 32 prompts, not campaign development. TP2 and TP1 can follow different BF16 token trajectories; no output filtering. DP2 simultaneous throughput requires a separate run, not inferred from these single-request figures.'))
    (OUT/'analysis.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(branches_equal=branches_equal,r20_delta=delta,r23=result['r23']),indent=2))


if __name__=='__main__':main()
