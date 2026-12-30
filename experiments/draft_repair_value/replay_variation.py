"""Describe timing differences for identical action/repair paths. No selection."""
import argparse
from statistics import median
from paths import RESULTS, read, write
from planning import FRACTION


def variation(out):
    design = read(out / 'design.json')
    cases = read(RESULTS / design['source'] / 'analysis/cases.json')
    estimates = read(out/'analysis.json')
    simple = design['simple']
    results = {}
    for method in ('value','oracle'):
        pairs = []
        for num, c in enumerate(cases):
            plans = c['budgets'][FRACTION]
            equal = plans['paths'][simple] == plans['paths'][method]
            diff = (plans['cost_ns'][simple]-plans['cost_ns'][method])/1e6
            if equal:
                assert diff == 0.
            source = read(out / f'replay{num:02d}.json')
            assert c['id'] == source['id']
            for rep in source['records']:
                a = rep['outputs'][simple]['D_ms']
                b = rep['outputs'][method]['D_ms']
                pairs.append(dict(id=c['id'], rep=rep['rep'], identical=equal,
                                  predicted_ms_saved=diff, measured_ms_saved=a-b, measured_frac=1-b/a))
        eq = [p for p in pairs if p['identical']]
        groups = []
        for r in range(design['repetitions']):
            base = estimates['totals_ms'][simple]['per_repeat'][r]['D']
            split = {}
            for flag, label in [(True,'identical'),(False,'different')]:
                subset = [p for p in pairs if p['rep']==r and p['identical']==flag]
                split[label] = sum(x['measured_ms_saved'] for x in subset)
            assert abs(sum(split.values()) - (base-estimates['totals_ms'][method]['per_repeat'][r]['D'])) < .0001
            groups.append(split)
        results[method] = dict(identical_prompts=len(set(p['id'] for p in eq)), pairs=pairs,
                 by_repeat_ms_saved=groups,
                 median_absolute_pair_frac_if_identical=median(abs(p['measured_frac']) for p in eq) if eq else None)
    return results


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('run')
    out = RESULTS / p.parse_args().run
    report = variation(out)
    write(out / 'variation.json',report)
    print({m:{k:v for k,v in group.items() if k!='pairs'} for m,group in report.items()})
