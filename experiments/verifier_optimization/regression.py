"""Old 96 prompts; unchanged AR versus varied drafts using the frozen verifier."""
import argparse
import json
import torch
from common import ROOT, PREVIOUS, SOURCE, save, regression_rows, first_difference
from selective_runtime import setup_selective
from neuron_mask_explore import install_channels


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);a=p.parse_args()
    out=ROOT/'results'/a.out;out.mkdir(parents=True,exist_ok=False)
    rows=regression_rows()
    prior=[json.loads(s) for s in (PREVIOUS/'results/a_regression_resume2/records.jsonl').read_text().splitlines()]
    old={r['id']:r for r in prior}
    rows.sort(key=lambda r:(old[r['id']]['outputs']['native:category_k4']['first_difference'] is None,r['id']))
    save(out/'design.json',dict(style='selective_lt',algorithms=str(ROOT/'results/lt_screen/chosen.json'),
         rows=[r['id'] for r in rows],tokens=64,independent_test=False,original_ar_unchanged=True,
         draft_configs=['fullw8_k8','category75_k4','category50_k4']))
    h,runner,plans=setup_selective(lt_path=ROOT/'results/lt_screen/chosen.json')
    runner.capture_style('selective_lt')
    for c in sorted({r['category'] for r in rows}):
        for width in (50,75):
            name=f'{width}:category:{c}';install_channels(h,plans[name]);runner.capture(name,1)
    records=[]
    with (out/'records.jsonl').open('x') as f:
        for i,row in enumerate(rows):
            ids=torch.tensor([row['input_ids']],device='cuda');runner.select_style('native')
            ref=runner.generate(ids,n=64,action='full')
            outputs={}
            runner.select_style('selective_lt')
            for name,action,k in [('fullw8_k8','100:fullw8',8),('category75_k4',f'75:category:{row["category"]}',4),('category50_k4',f'50:category:{row["category"]}',4)]:
                value=runner.generate(ids,n=64,action=action,k=k)
                value['first_difference']=first_difference(ref['tokens'],value['tokens']);outputs[name]=value
            runner.select_style('native');repeat=runner.generate(ids,n=64,action='full')
            record=dict(id=row['id'],category=row['category'],reference=ref,outputs=outputs,
                        ar_matches_old=ref['tokens']==old[row['id']]['reference']['tokens'],
                        ar_repeat_equal=ref['tokens']==repeat['tokens'])
            f.write(json.dumps(record)+'\n');f.flush();records.append(record)
            print('REGRESSION',i+1,len(rows),'mismatches',sum(any(v['first_difference'] is not None for v in r['outputs'].values()) for r in records),flush=True)
    summary=dict(prompts=len(records),mismatches={m:sum(r['outputs'][m]['first_difference'] is not None for r in records) for m in outputs},
                 ar_old_matches=sum(r['ar_matches_old'] for r in records),ar_repeats_stable=all(r['ar_repeat_equal'] for r in records))
    save(out/'summary.json',summary);print('SUMMARY',json.dumps(summary),flush=True)


if __name__=='__main__':main()
