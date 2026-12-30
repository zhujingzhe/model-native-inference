"""R23 actual TP2/DP2 comparison; different GPU counts explicitly labeled."""
import json
from pathlib import Path
from probe import dump
from roadmap_long_common import CAMPAIGN
from roadmap_long_framework_analysis import pair


def main():
    c=CAMPAIGN;names=['framework_native_v2_post','framework_native_tp2','framework_native_tp2_legacy',
        'framework_native_dp2','framework_draft_tp2','framework_dflash','framework_custom_full8_post'];runs={}
    for name in names:
        path=c/name;assert (path/'completion.json').exists(),name
        runs[name]=dict(design=json.loads((path/'design.json').read_text()),summary=json.loads((path/'summary.json').read_text()),
            records=json.loads((path/'records.json').read_text()))
    pairs=[('framework_native_tp2','framework_native_dp2'),('framework_draft_tp2','framework_native_tp2'),
        ('framework_draft_tp2','framework_native_tp2_legacy'),('framework_native_tp2','framework_native_v2_post'),
        ('framework_native_dp2','framework_native_v2_post'),('framework_native_tp2','framework_dflash'),
        ('framework_native_tp2','framework_custom_full8_post')]
    comparisons=[]
    for name,ref in pairs:
        a,b=runs[name],runs[ref];ga=a['design']['tp']*a['design']['dp'];gb=b['design']['tp']*b['design']['dp']
        comparisons.append(dict(method=name,reference=ref,method_gpus=ga,reference_gpus=gb,same_gpu_budget=ga==gb,
            by_concurrency={key:dict(D=pair(a['records'],b['records'],int(key),'decode_ms'),
                total=pair(a['records'],b['records'],int(key),'total_ms'),
                throughput_ratio=a['summary'][key]['tokens_per_second']/b['summary'][key]['tokens_per_second'],
                per_gpu_throughput_ratio=a['summary'][key]['tokens_per_gpu_second']/b['summary'][key]['tokens_per_gpu_second'])
                for key in a['summary'].keys()&b['summary'].keys()}))
    out=c/'multi_gpu';out.mkdir(exist_ok=True);(out/Path(__file__).name).write_bytes(Path(__file__).read_bytes())
    dump(out/'analysis.json',dict(comparisons=comparisons,summaries={name:r['summary'] for name,r in runs.items()},
        limits='Actual synchronized waves; C1 bootstrap only. TP2vsDP2 share2GPUbudget and3GiB KV/GPU but differentweightreplication. TP1 comparisons explicitly use differentreservedGPUcounts. Newlayout isTP2target+TP2independent4Bdrafter, not a new sparsepipeline. TP2/DP2 DFlash not measured.'))
    print('MULTI_GPU_COMPLETE')


if __name__=='__main__':main()
