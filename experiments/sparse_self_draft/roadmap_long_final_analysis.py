"""Frozen final-test analysis and standalone scientific figures."""
import json
from pathlib import Path
import shutil
import numpy as np
from probe import dump
from roadmap_long_common import CAMPAIGN
from roadmap_long_framework_analysis import pair
from runtime_analyze import paired_summary


def prototype_pair(records,method,ref,field,domain='all'):
    groups={}
    for row in records:
        if domain=='all' or row['dataset']==domain:groups.setdefault(row['id'],[]).append(row)
    rows=[]
    for key,values in groups.items():
        a=[r['outputs'][ref] for r in values];b=[r['outputs'][method] for r in values]
        get=lambda r:r['prefill_ms']+r['decode_ms'] if field=='total_ms' else r[field]
        rows.append(dict(id=key,dataset=values[0]['dataset'],d_tokens=63 if field=='decode_ms' else 64 if field=='total_ms' else 1,
            baseline_ms=float(np.median([get(r) for r in a])),spec_ms=float(np.median([get(r) for r in b])),
            equal=all(x['tokens']==y['tokens'] for x,y in zip(a,b)),
            baseline_repeat_stable=all(r['tokens']==a[0]['tokens'] for r in a),
            spec_repeat_stable=all(r['tokens']==b[0]['tokens'] for r in b)))
    return paired_summary(rows)


def main():
    c=CAMPAIGN;policy=json.loads((c/'final_selection.json').read_text())
    assert policy['status']=='frozen' and (c/'final_holdout/completion.json').exists()
    out=c/'final_analysis';out.mkdir(exist_ok=True)
    shutil.copy2(__file__,out/Path(__file__).name)
    rows=[json.loads(s) for s in (c/'final_holdout/test.jsonl').read_text().splitlines()]
    assert len(rows)==384 and len({r['id'] for r in rows})==128
    expected={r['id'] for r in json.loads((c/'reserved_holdout.json').read_text())['test']}
    assert {r['id'] for r in rows}==expected
    assert len({(r['id'],r['repeat']) for r in rows})==384
    assert {r['repeat'] for r in rows}=={0,1,2}
    for r in rows:
        assert set(r['outputs'])==set(policy['prototype_methods'])
        for name,v in r['outputs'].items():
            assert len(v['tokens'])==64 and v['d_tokens']==63
            assert np.isfinite(v['prefill_ms']) and np.isfinite(v['decode_ms'])
            assert v['prefill_ms']>0 and v['decode_ms']>0
            if name!='ar':
                assert v['accepted']+v['rounds']+v['tail']==63
                assert v['bonus']+v['rejected']==v['rounds']
    domains=['all',*sorted({r['dataset'] for r in rows})];methods=policy['prototype_methods']
    stats={m:{ref:{d:{field:prototype_pair(rows,m,ref,field,d) for field in ('decode_ms','prefill_ms','total_ms')}
        for d in domains} for ref in methods} for m in methods}
    dump(out/'prototype.json',stats)
    framework={};raw={}
    for job in policy['framework_test_runs']:
        name=job['name'];path=c/name
        assert (path/'completion.json').exists(),name
        data=json.loads((path/'records.json').read_text());assert len(data)==384
        assert len({r['id'] for r in data})==128 and all(r['concurrency']==1 for r in data)
        assert {r['id'] for r in data}==expected
        assert len({(r['id'],r['repeat']) for r in data})==384
        assert {r['repeat'] for r in data}=={0,1,2}
        for r in data:
            assert len(r['tokens'])==64 and r['d_tokens']==63 and r['first_chunk_tokens']==1
            assert all(np.isfinite(r[k]) and r[k]>0 for k in ('prefill_ms','decode_ms','total_ms'))
            assert abs(r['prefill_ms']+r['decode_ms']-r['total_ms'])<1e-5
        raw[name]=data
        framework[name]=dict(design=json.loads((path/'design.json').read_text()),summary=json.loads((path/'summary.json').read_text()),comparisons={})
        assert framework[name]['design']['evaluation_epoch']=='final_frozen_test'
        assert framework[name]['design']['split']=='test'
    for name,r in framework.items():
        d=r['design']
        for ref,s in framework.items():
            q=s['design']
            if (d['tp'],d['dp'])!=(q['tp'],q['dp']):continue
            r['comparisons'][ref]={domain:{field:pair([v for v in raw[name] if domain=='all' or v['dataset']==domain],
                [v for v in raw[ref] if domain=='all' or v['dataset']==domain],1,field)
                for field in ('decode_ms','total_ms')} for domain in domains}
    dump(out/'framework.json',framework)
    eos_ids={151645,151643}
    def eos_audit(data):
        grouped={}
        for r in data:grouped.setdefault(r['id'],[]).append(r)
        positions={key:next((i for i,t in enumerate(values[0]['tokens']) if t in eos_ids),None)
            for key,values in grouped.items()}
        return dict(prompts=len(grouped),first_eos_position=positions,
            eos_before_last_token=sum(v is not None and v<63 for v in positions.values()),
            eos_any=sum(v is not None for v in positions.values()))
    dump(out/'eos_scope.json',dict(prototype={m:eos_audit([dict(id=r['id'],**r['outputs'][m]) for r in rows]) for m in methods},
        framework={m:eos_audit(v) for m,v in raw.items()},
        rule='Fixed64 ignoreEOS primary retains everyprompt. Counts use first repetition, zero-basedposition. No counterfactual natural-EOS speed inferred fromtruncating timedrecords. Natural-EOS answers reported separately.'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(2,2,figsize=(15,10),layout='constrained')
    names=list(methods);labels={'ar':'AR','uniform75':'W75 K2','r02':'R02 K2','full2':'Full W8 K2','full_best':'Full W8 K8'}
    values=[stats[n]['ar']['all']['decode_ms']['spec_ms_per_token'] for n in names]
    axes[0,0].bar([labels.get(n,n) for n in names],values,color=['#738391','#638ec6','#638ec6','#29a080','#157158'])
    axes[0,0].set(ylabel='Decode ms/token (lower is better)',title='A. Prototype: frozen 128-prompt test')
    for i,v in enumerate(values):axes[0,0].text(i,v+.05,f'{v:.2f}',ha='center')
    jobs=policy['framework_test_runs'];names=[j['name'] for j in jobs if j.get('gpus','1')=='1']
    labels=[next(j.get('label',j['name']) for j in jobs if j['name']==n) for n in names]
    values=[]
    for n in names:
        groups={}
        for r in raw[n]:groups.setdefault(r['id'],[]).append(r['total_ms'])
        values.append(float(np.mean([np.median(v) for v in groups.values()])))
    axes[0,1].bar(labels,values,color='#638ec6');axes[0,1].tick_params(axis='x',labelrotation=20)
    axes[0,1].set(ylabel='Mean prompt-median total ms/request',title='B. Framework: frozen 128-prompt test, C1')
    for i,v in enumerate(values):axes[0,1].text(i,v+3,f'{v:.0f}',ha='center')
    curves=[('framework_native_v2_post','Native V2'),('framework_custom_sparse','W75 K2 (initial epoch)'),
        ('framework_custom_full8_post','Full W8 K8'),('framework_draft','Independent 4B'),('framework_dflash','DFlash')]
    for name,label in curves:
        path=c/name/'summary.json'
        if not path.exists():continue
        data=json.loads(path.read_text());xs=sorted(map(int,data));ys=[data[str(x)]['tokens_per_gpu_second'] for x in xs]
        axes[1,0].plot(xs,ys,marker='o',label=label)
    axes[1,0].set(xlabel='Synchronized wave concurrency',ylabel='Generated tokens/s/GPU',
        title='C. Development concurrency (descriptive; fixed 64 tokens)',xscale='log');axes[1,0].set_xticks([1,2,4,8,16],['1','2','4','8','16']);axes[1,0].legend(fontsize=8)
    primary=json.loads((c/'quality/summary.json').read_text());manual=json.loads((c/'quality/answer_sensitivity.json').read_text())['summary']
    names=['ar','verified_full','draft_only','skip_half','math_boost','math_attenuate','matched_random','high_activation']
    labels=['AR','Full W8','Draft only','Skip half','Math +','Math -','Random','High act.'];xs=np.arange(len(names))
    axes[1,1].bar(xs-.19,[primary[n]['correct'] for n in names],width=.38,label='Frozen parser',color='#738391')
    axes[1,1].bar(xs+.19,[manual[n]['correct'] for n in names],width=.38,label='Post-hoc answer audit',color='#29a080')
    axes[1,1].set_xticks(xs,labels,rotation=30);axes[1,1].set(ylabel='Completed numeric/copy correct /112',ylim=(0,128),
        title='D. Prototype quality development (numeric/copy scoring)');axes[1,1].legend(fontsize=8,loc='upper center',ncol=2)
    fig.savefig(out/'campaign_results.png',dpi=180);fig.savefig(out/'campaign_results.pdf');plt.close(fig)
    dump(out/'completion.json',dict(status='complete',selection_changed=False,prototype_prompts=128,framework_runs=list(framework),
        record_audit='128 declared IDs x3 unique repetitions, full frozen method set,64 tokens,positive finite P/D/total,prototype acceptance conservation,framework P+D=total andfirst chunk=1; allpassed.',
        uncertainty='C1 speed intervals use prompt/domain bootstrap; reused development scores remain exploratory. Quality chart is developmental, post-hoc sensitivity explicit.'))
    print('FINAL_ANALYSIS_COMPLETE',out)


if __name__=='__main__':main()
