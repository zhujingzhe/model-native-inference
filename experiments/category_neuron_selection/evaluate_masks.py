"""Closed-loop matched-cost category experiment, not hindsight per-prompt routing."""
import argparse
import json
from pathlib import Path
import random
import time
import torch
from common import ROOT, CATEGORIES, MODEL, save
from experiment_runtime import setup, add_plan, remove_plan, direct
from runtime_followup import GraphRunner


def actions_for(category,width,variant='category'):
    wrong=CATEGORIES[(CATEGORIES.index(category)+1)%len(CATEGORIES)]
    return {'global':f'{width:g}:global','category':f'{width:g}:category:{category}',
        'blend':f'{width:g}:blend:{category}','wrong':f'{width:g}:category:{wrong}',
        'shuffle':f'{width:g}:shuffle:{category}','random':f'{width:g}:random'}


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=['screen','validation','test','quality'],required=True)
    p.add_argument('--out',required=True);p.add_argument('--width',type=float)
    p.add_argument('--per-category',type=int);p.add_argument('--repeats',type=int,default=1)
    p.add_argument('--variant',choices=['category','blend'],default='category')
    p.add_argument('--quality-split',choices=['validation','test'],default='test')
    p.add_argument('--max-quality-tokens',type=int,default=512)
    p.add_argument('--quality-inputs',type=Path)
    p.add_argument('--categories',nargs='+',choices=CATEGORIES)
    a=p.parse_args();out=ROOT/'results'/a.out;out.mkdir(parents=True,exist_ok=False)
    if a.stage in ('test','quality') and (a.stage!='quality' or a.quality_split=='test'):
        freeze=json.loads((ROOT/'frozen.json').read_text())
        assert a.width==freeze['width'] and a.variant==freeze['variant']
        rows=json.loads((ROOT/'data/reserved_test.json').read_text())['test']
    else:rows=json.loads((ROOT/'data/development.json').read_text())['validation']
    if a.quality_inputs:
        assert a.stage=='quality'
        rows=json.loads(a.quality_inputs.read_text())['test']
    plans=torch.load(ROOT/'masks/plans.pt',map_location='cpu',weights_only=True)
    h,runner,meta=setup(plans)
    check_ids=torch.tensor([rows[0]['input_ids']],device='cuda')
    graph_tokens=direct(runner,check_ids,'full',n=16)['tokens']
    eager_tokens=GraphRunner.generate(runner,check_ids,n=16,action='full',eager=True)['tokens']
    assert graph_tokens==eager_tokens,'Full graph/eager state check failed'
    meta.update(model=MODEL,stage=a.stage,width=a.width,variant=a.variant,
        known_label_zero_cost=True,same_kernel_for_every_mask=True,
        draft_quantization='W8 FFN, head, QKV/O; BF16 target unchanged',
        prefill='full BF16 for all, NOT accelerated',torch=torch.__version__,
        arguments={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},
        full_graph_eager_check=True,strict_lossless=False,
        quality='natural EOS' if a.stage=='quality' else 'fixed length; not an answer-quality score')
    save(out/'metadata.json',meta)
    width_list=(50,75,87.5) if a.stage=='screen' else (a.width,)
    records=[];started=time.time()
    with (out/'records.jsonl').open('x') as stream:
        for width in width_list:
            assert width in (50,75,87.5)
            jobs=[]
            for ci,category in enumerate(CATEGORIES):
                if a.categories and category not in a.categories:continue
                subset=[r for r in rows if r['category']==category]
                if not subset:continue
                if a.per_category:subset=subset[:a.per_category]
                if a.stage=='screen':subset=subset[:2]
                jobs.append((ci,category,subset))
            resident=a.stage=='test'
            if resident:
                names={f'{width:g}:global'}
                for category in CATEGORIES:
                    actions=actions_for(category,width)
                    names.update((actions[a.variant],actions['wrong']))
                before_bytes=torch.cuda.memory_allocated();cold_start=time.perf_counter()
                sizes={name:add_plan(h,runner,plans[name]) for name in sorted(names)}
                torch.cuda.synchronize()
                save(out/'resident_library.json',dict(packed_ffn_bytes=sizes,
                    allocated_before_bytes=before_bytes,allocated_after_bytes=torch.cuda.memory_allocated(),
                    reserved_bytes=torch.cuda.memory_reserved(),cold_pack_and_capture_seconds=time.perf_counter()-cold_start,
                    all_category_masks_resident=True,online_weight_copy=False,
                    routing='known task label; select a pre-captured graph, no tensor repacking on the request path',
                    scope='Original BF16 plus full-W8 control and global/category banks all remain resident'))
                jobs=[(ci,category,[r]) for ci,category,subset in jobs for r in subset]
                random.Random(100145).shuffle(jobs)
            warmed=set()
            for ci,category,subset in jobs:
                actions=actions_for(category,width)
                if a.stage=='quality':
                    methods={'ar':('direct','full',0),'fullw8':('direct','100:fullw8',0),
                        'global':('direct',actions['global'],0),a.variant:('direct',actions[a.variant],0)}
                else:
                    labels=list(actions) if a.stage in ('screen','validation') else ['global',a.variant,'wrong']
                    methods={'ar':('direct','full',0),'fullw8_k8':('spec','100:fullw8',8)}
                    methods.update({name:('spec',actions[name],4) for name in labels})
                    if a.stage=='test' and category=='math':
                        methods.update(global_k8=('spec',actions['global'],8),category_k8=('spec',actions[a.variant],8))
                    # Same fixed-length direct decode cost/trajectory controls.
                    direct_labels=['global','category','blend'] if a.stage=='screen' else ['global',a.variant]
                    methods.update({'direct_'+name:('direct',actions[name],0) for name in direct_labels})
                    methods['direct_fullw8']=('direct','100:fullw8',0)
                needed=sorted({action for _,action,_ in methods.values()}-{'full','100:fullw8'})
                if not resident:
                    sizes={name:add_plan(h,runner,plans[name]) for name in needed}
                    save(out/f'library_{width:g}_{category}.json',dict(packed_ffn_bytes=sizes,
                        allocated_bytes=torch.cuda.memory_allocated(),reserved_bytes=torch.cuda.memory_reserved(),
                        note='resident subset for matched-mask measurement, not all-category serving library'))
                def call(method,ids,warm=False):
                    mode,action,k=method
                    if a.stage=='quality':return direct(runner,ids,action,n=16 if warm else a.max_quality_tokens,natural=not warm)
                    n=16 if warm else (32 if a.stage=='screen' else 64)
                    return direct(runner,ids,action,n=n) if mode=='direct' else runner.generate(ids,n=n,action=action,k=k)
                ids=torch.tensor([subset[0]['input_ids']],device='cuda')
                if category not in warmed:
                    before=direct(runner,ids,'full',n=16)['tokens']
                    for method in methods.values():call(method,ids,True)
                    assert before==direct(runner,ids,'full',n=16)['tokens'],'Request reset after approximate/speculative decode failed'
                    warmed.add(category)
                for ri,row in enumerate(subset):
                    ids=torch.tensor([row['input_ids']],device='cuda')
                    for repeat in range(a.repeats):
                        order=list(methods);random.Random(100142+ri+100*repeat+1000*ci).shuffle(order)
                        outputs={name:call(methods[name],ids) for name in order}
                        if a.stage=='quality':
                            for value in outputs.values():value['text']=h.tokenizer.decode(value['tokens'],skip_special_tokens=True)
                        record=dict(id=row['id'],category=category,width=width,repeat=repeat,outputs=outputs,
                            all_category_masks_resident=resident)
                        records.append(record);stream.write(json.dumps(record,ensure_ascii=False)+'\n');stream.flush()
                    print('EVALUATE',a.stage,width,category,ri+1,len(subset),'records',len(records),'elapsed',round(time.time()-started,1),flush=True)
                if not resident:
                    for name in needed:remove_plan(h,runner,name)
                    torch.cuda.empty_cache()
            if resident:
                profile=[]
                for category in CATEGORIES:
                    row=next(r for r in rows if r['category']==category)
                    ids=torch.tensor([row['input_ids']],device='cuda');actions=actions_for(category,width)
                    outputs={name:runner.generate(ids,n=64,action=action,k=k,profile=True)
                        for name,action,k in [('global',actions['global'],4),(a.variant,actions[a.variant],4),('fullw8_k8','100:fullw8',8)]}
                    profile.append(dict(id=row['id'],category=category,outputs=outputs))
                save(out/'profile.json',dict(records=profile,note='Separate instrumented pass, NOT mixed into primary timings'))
                lookup={c:actions_for(c,width)[a.variant] for c in CATEGORIES}
                tick=time.perf_counter_ns()
                for _ in range(10000):
                    for category in CATEGORIES:action=lookup[category]
                save(out/'routing.json',dict(known_label_lookup_ns=(time.perf_counter_ns()-tick)/60000,
                    classifier_included=False,graph_dispatch_already_in_decode_timing=True,online_weight_copy=False))
    save(out/'complete.json',dict(records=len(records),elapsed_seconds=time.time()-started,
        metadata=meta,peak_allocated_bytes=torch.cuda.max_memory_allocated()))


if __name__=='__main__':main()
