"""Directed rollback/cache tests plus natural-EOS regression for the new verifier."""
import argparse
import json
import torch
from common import ROOT, save, regression_rows
from selective_runtime import setup_selective
from recovery_runtime import natural_generate
from phase_a_state import directed
from neuron_mask_explore import install_channels


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);a=p.parse_args()
    out=ROOT/'results'/a.out;out.mkdir(parents=True,exist_ok=False)
    allrows=regression_rows()
    rows=[next(r for r in allrows if r['category']==c) for c in
          ('math','code','classification','summarization','information_extraction','creative_writing')]
    h,runner,plans=setup_selective(max_cache=4096,lt_path=ROOT/'results/lt_screen/chosen.json')
    runner.capture_style('selective_lt')
    for c in ('math','code'):
        action=f'75:category:{c}';install_channels(h,plans[action]);runner.capture(action,1)
    original_verify=runner.verify
    def candidate_verify(tokens,prefix,style='native',eager=False):
        # Reuse prior directed assertions unchanged; redirect ONLY its old
        # candidate label. Ordinary AR is untouched and saved in each test.
        return original_verify(tokens,prefix,'selective_lt' if style=='row_linears' else style,eager)
    runner.verify=candidate_verify
    states=[]
    for row in rows[:2]:
        ids=torch.tensor([row['input_ids']],device='cuda')
        for k in (4,8):
            for anchor in (0,16):states.extend(dict(id=row['id'],style='selective_lt',**r) for r in directed(runner,ids,k,anchor))
    ids=torch.tensor([rows[0]['input_ids']],device='cuda')
    long_ids=ids.repeat(1,4000//ids.shape[1]+1)[:,:4000]
    states.extend(dict(id='synthetic_cache_boundary4000',style='selective_lt',**r) for r in directed(runner,long_ids,8,16))
    runner.verify=original_verify;save(out/'state_tests.json',states)
    natural=[]
    for row in rows:
        ids=torch.tensor([row['input_ids']],device='cuda');runner.select_style('native')
        ref=natural_generate(runner,ids,n=2048)
        runner.select_style('selective_lt');full=natural_generate(runner,ids,'100:fullw8',8,n=2048)
        entry=dict(id=row['id'],category=row['category'],reference=ref,fullw8=full,
                   full_equal=ref['tokens']==full['tokens'])
        if row['category'] in ('math','code'):
            cat=natural_generate(runner,ids,f'75:category:{row["category"]}',4,n=2048)
            entry.update(category75=cat,category_equal=cat['tokens']==ref['tokens'])
        natural.append(entry);save(out/'natural.json',natural)
        print('NATURAL',row['id'],len(ref['tokens']),ref['eos'],entry['full_equal'],entry.get('category_equal'),flush=True)
    synthetic=[];ids=torch.tensor([rows[0]['input_ids']],device='cuda');runner.select_style('native')
    ref=runner.generate(ids,n=32,action='full')['tokens'];original_eos=h.model.generation_config.eos_token_id
    try:
        for index in (2,4,8):
            h.model.generation_config.eos_token_id=ref[index]
            expected=natural_generate(runner,ids,n=32)
            runner.select_style('selective_lt');actual=natural_generate(runner,ids,'100:fullw8',8,n=32)
            assert expected['tokens']==actual['tokens'] and actual['eos']
            synthetic.append(dict(eos_token=ref[index],expected=expected['tokens'],actual=actual['tokens']))
    finally:h.model.generation_config.eos_token_id=original_eos
    save(out/'synthetic_eos.json',synthetic)
    summary=dict(style='selective_lt',directed_tests=len(states),synthetic_eos_tests=len(synthetic),
         natural_prompts=len(natural),natural_mismatches=sum(not r['full_equal'] or not r.get('category_equal',True) for r in natural),
         truncated=sum(r['reference']['truncated'] for r in natural),scope='historical regression, no new quality scoring or independent test')
    save(out/'summary.json',summary);print('STATE_SUMMARY',json.dumps(summary),flush=True)


if __name__=='__main__':main()
