"""Reproduce bounded MoE route, local-cost, and held-prompt cost diagnostics."""
import json
from pathlib import Path
import numpy as np
from roadmap_long_common import CAMPAIGN
from probe import DATASETS,dump
from runtime_analyze import paired_summary


def main():
    p=CAMPAIGN/'moe_diagnostic_v2';(p/Path(__file__).name).write_bytes(Path(__file__).read_bytes())
    rs=json.loads((p/'unions.json').read_text());ids=sorted({r['id'] for r in rs})
    y=np.array([r['verify_gpu_ms'] for r in rs]);k=np.array([r['k'] for r in rs])
    u=np.array([np.mean(r['draft_router_top8_union']) for r in rs]);t=np.array([np.mean(r['verify_union']) for r in rs]);loo={}
    for name,extra in [('k_only',None),('k_plus_draft_union',u),('k_plus_true_union_oracle',t)]:
        x=np.stack([np.ones(len(rs)),k==2,k==4]+([] if extra is None else [extra]),1).astype(float);pred=np.zeros(len(rs))
        for pid in ids:
            held=np.array([r['id']==pid for r in rs]);coef=np.linalg.lstsq(x[~held],y[~held],rcond=None)[0];pred[held]=x[held]@coef
        loo[name]=dict(mae_ms=float(abs(pred-y).mean()),rmse_ms=float(np.mean((pred-y)**2)**.5),
            per_prompt_mse={pid:float(np.mean((pred[[r['id']==pid for r in rs]]-y[[r['id']==pid for r in rs]])**2)) for pid in ids},predictions_ms=pred.tolist())
    base=loo['k_only']['per_prompt_mse'];actual=loo['k_plus_draft_union']['per_prompt_mse'];rng=np.random.default_rng(9303226);samples=[]
    for _ in range(5000):
        chosen=[]
        for domain in DATASETS:
            pool=sorted({r['id'] for r in rs if r['dataset']==domain});chosen.extend(rng.choice(pool,len(pool)))
        samples.append(np.mean([base[i]-actual[i] for i in chosen]))
    ci=np.quantile(samples,[.025,.975]).tolist()
    report=dict(scope='24 K-specific records from8 development prompts; leave-one-prompt-out, exploratory no new independent test',models=loo,
        draft_increment_mse_ci95=ci,bootstrap='5000 prompt resamples stratified by4domains; does not refit LOO predictions inside bootstrap',
        warning='True verification union uses future information and is explanatory oracle, not deployable. Component replay timing, not generation D. K1 draft union constant. Per-expert token counts were not retained; no claim about dispatch occupancy beyond union.',
        decision='No stable incremental signal; stop this predictor' if ci[0]<=0 else 'Positive prerequisite signal only; no speedup yet')
    dump(p/'cost_prediction.json',report)
    coverage=json.loads((p/'coverage.json').read_text());local=json.loads((p/'local_costs.json').read_text());routes=json.loads((p/'routing.json').read_text())
    summary=dict(coverage={key:sum(coverage[key]) for key in ('unseen_per_layer','below8_per_layer','below32_per_layer')},
        local={origin:{method:dict(relative_mse=float(np.mean([r['relative_mse'][method] for r in local if r['origin']==origin])),
            gpu_ms=float(np.mean([r['gpu_ms'][method] for r in local if r['origin']==origin])) if method in local[0]['gpu_ms'] else None)
            for method in local[0]['relative_mse']} for origin in ('native','draft')},
        routes={regime:{action:dict(n=len([r for r in routes if r['regime']==regime and r['action']==action]),
            mean_overlap=float(np.mean([r['route_overlap'] for r in routes if r['regime']==regime and r['action']==action])),
            accepted_mean=float(np.mean([r['accepted'] for r in routes if r['regime']==regime and r['action']==action])) if regime=='free' else None)
            for action in ('quant8','top4','narrow8','narrow4')} for regime in ('fixed','free')},
        unions={str(kk):dict(verify_mean=float(t[k==kk].mean()),draft_mean=float(u[k==kk].mean()),gpu_ms=float(y[k==kk].mean()),
            draft_correlation=float(np.corrcoef(u[k==kk],t[k==kk])[0,1]) if np.std(u[k==kk])>0 else None,
            true_union_cost_correlation=float(np.corrcoef(t[k==kk],y[k==kk])[0,1])) for kk in (1,2,4)},
        scope='Three intervention layers8/24/40,24 calibration prompts,8 development prompts. Fixed-token predictions are not accepted autoregressive chains. No macro latency inferred from local kernels.')
    dump(p/'analysis.json',summary)
    paths={name:CAMPAIGN/f'moe_width{name}' for name in ('768','512_norm','512_shrink')}
    if all((path/'completion.json').exists() for path in paths.values()):
        observed={name:[json.loads(s) for s in (path/'validation.jsonl').read_text().splitlines()] for name,path in paths.items()}
        by_prompt={name:{pid:sorted([r for r in rs if r['id']==pid],key=lambda r:r['repeat']) for pid in {r['id'] for r in rs}} for name,rs in observed.items()}
        base=by_prompt['768'];comparisons={}
        for name,groups in by_prompt.items():
            raw=[];normalized=[]
            for pid,vs in groups.items():
                bs=base[pid];bd=float(np.median([r['outputs']['top4']['decode_ms'] for r in bs]));vd=float(np.median([r['outputs']['top4']['decode_ms'] for r in vs]))
                ba=float(np.median([r['outputs']['ar']['decode_ms'] for r in bs]));va=float(np.median([r['outputs']['ar']['decode_ms'] for r in vs]))
                row=dict(id=pid,dataset=vs[0]['dataset'],d_tokens=63,baseline_ms=bd,spec_ms=vd,
                    equal=all(a['outputs']['top4']['tokens']==b['outputs']['top4']['tokens'] for a,b in zip(vs,bs)),
                    baseline_repeat_stable=all(r['outputs']['top4']['tokens']==bs[0]['outputs']['top4']['tokens'] for r in bs),
                    spec_repeat_stable=all(r['outputs']['top4']['tokens']==vs[0]['outputs']['top4']['tokens'] for r in vs))
                raw.append(row);normalized.append(dict(row,spec_ms=vd*ba/va))
            ss=json.loads((paths[name]/'validation_summary.json').read_text())
            comparisons[name]=dict(raw_vs_fullwidth=paired_summary(raw),ar_normalized_vs_fullwidth=paired_summary(normalized),
                own_ar=ss['top4']['vs_ar'],acceptance=ss['top4']['acceptance'])
        dump(p/'macro_comparisons.json',dict(comparisons=comparisons,
            caveat='Separate processes because two expert banks do not jointly fit the80GiB card; each includes same AR control and3 interleaved repeats. Raw and per-promptAR-normalized timing both retained.',
            scope='8 development prompts, fixed32 W8 layers/rescue32–39 and top4 elsewhere; no final test or universal MoE claim.',
            decision='All three slower than own AR; no width candidate expanded to32 or final128'))
    print('MOE_ANALYSIS',ci,report['decision'])


if __name__=='__main__':main()
