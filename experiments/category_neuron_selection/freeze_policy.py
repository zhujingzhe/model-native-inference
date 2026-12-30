"""Freeze the prespecified screen choice before any final-test generation."""
import json
import time
import numpy as np
from common import ROOT, save


def main():
    dest=ROOT/'frozen.json';assert not dest.exists()
    choice=json.loads((ROOT/'development_choice.json').read_text())
    summary=json.loads((ROOT/'results/validation/summary.json').read_text())
    assert (ROOT/'results/validation/complete.json').exists()
    audit=json.loads((ROOT/'data/overlap_audit.json').read_text())
    assert not any(audit['overlaps'].values())
    selected=summary[str(choice['width'])]['all'][choice['variant']]
    assert (ROOT/'results/math_k_development/complete.json').exists()
    math_rows=[json.loads(s) for s in (ROOT/'results/math_k_development/records.jsonl').read_text().splitlines()]
    ids=sorted({r['id'] for r in math_rows})
    math_stats={m:float(np.mean([np.median([r['outputs'][m]['decode_ms'] for r in math_rows if r['id']==key]) for key in ids])) for m in math_rows[0]['outputs']}
    save(dest,dict(**choice,frozen_at=time.time(),validation=selected,
        test='96 unseen prompts, 3 fixed-64-token repetitions; independent prompt bootstrap stratified by category',
        known_category='zero-cost ground-truth task label; no best-mask per prompt oracle',
        quality='natural EOS or 512-token cap; direct BF16/full-W8/global/category; frozen numeric parser and isolated MBPP tests',
        task_library='all six category masks resident in final timing; shuffled request order; no per-request weight copies',
        quality_claim='No 2pp quality budget or strict lossless claim',
        math_secondary=dict(development_mean_D_ms=math_stats,test_both_K4_K8=True,
            motivation='Development suggested math can benefit from half-width; independent-test subgroup confirmation, not a per-prompt oracle',
            chosen_category=min(('fullw8_k8','category_k4','category_k8'),key=math_stats.get),
            chosen_global=min(('fullw8_k8','global_k4','global_k8'),key=math_stats.get)),
        selection_does_not_change_after_validation=True))
    print('FROZEN',choice,'validation_speedup',selected['comparisons']['global']['speedup'])


if __name__=='__main__':main()
