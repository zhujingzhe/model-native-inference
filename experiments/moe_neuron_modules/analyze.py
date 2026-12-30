"""CPU-only discovery and grouped uncertainty. No sklearn/scipy dependencies."""
import argparse
from collections import Counter
import itertools
import json
from pathlib import Path

import numpy as np

SEED = 20261012
LAYERS = [23, 31, 39]


def dump(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n")


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)


def grouped_ci(values, groups):
    values = np.asarray(values, float)
    groups = np.asarray(groups)
    valid = np.isfinite(values)
    unique = np.unique(groups[valid])
    if not len(unique):
        return dict(n=0, groups=0, mean=None, ci95=None)
    means = np.array([values[valid & (groups == g)].mean() for g in unique])
    rng = np.random.default_rng(SEED)
    boot = means[rng.integers(0, len(means), size=(2000, len(means)))].mean(1)
    return dict(n=int(valid.sum()), groups=len(unique), mean=float(means.mean()),
                ci95=np.quantile(boot, [.025, .975]).tolist())


def spherical_kmeans(neuron_patterns, k=8, seed=SEED):
    x = unit(neuron_patterns.astype(np.float64))
    rng = np.random.default_rng(seed)
    centers = x[rng.choice(len(x), k, replace=False)].copy()
    for _ in range(25):
        similarities = x @ centers.T
        labels = similarities.argmax(1)
        for c in range(k):
            selected = x[labels == c]
            centers[c] = selected.mean(0) if len(selected) else x[np.argmin(similarities.max(1))]
        centers = unit(centers)
    return (x @ centers.T).argmax(1)


def feature_fit(x, y):
    mean, std = x.mean(0), np.maximum(x.std(0), 1e-4)
    z = unit((x-mean) / std)
    centers = unit(np.stack([z[y == c].mean(0) for c in range(4)]))
    return mean, std, centers


def score_fit(fit, x):
    mean, std, centers = fit
    return unit((x-mean)/std) @ centers.T


def module_features(x, labels):
    return np.stack([np.abs(x[:, labels == c]).mean(1) if np.any(labels == c)
                     else np.zeros(len(x)) for c in range(8)], axis=1)


def module_channels(x, y, labels):
    a = np.abs(x)
    z = (a-a.mean(0)) / np.maximum(a.std(0), 1e-4)
    result = {}
    for op in range(4):
        contrast = z[y == op].mean(0) - z[y != op].mean(0)
        module_scores = np.array([contrast[labels == c].mean() if np.any(labels == c) else -np.inf
                                  for c in range(8)])
        chosen = int(module_scores.argmax())
        members = np.flatnonzero(labels == chosen)
        order = members[np.argsort(-contrast[members], kind="stable")]
        take = order[:16].tolist()
        fill = 16-len(take)
        if fill:
            take += [int(i) for i in np.argsort(-contrast, kind="stable") if i not in take][:fill]
        result[str(op)] = dict(module=chosen, channels=take, fill_outside_module=fill,
                               module_contrast=float(module_scores[chosen]))
    return result


def path_kernel(ids):
    top = ids[:, :, 0]
    transition = top[:, :-1].astype(int)*128 + top[:, 1:]
    kernel = np.zeros((len(ids), len(ids)), np.float64)
    for layer in range(transition.shape[1]):
        kernel += (transition[:, layer, None] == transition[None, :, layer])
    return kernel / transition.shape[1]


def path_predict(kernel, train, labels):
    scores = []
    for op in range(4):
        ix = np.flatnonzero(train & (labels == op))
        norm = np.sqrt(max(kernel[np.ix_(ix, ix)].mean(), 1e-8))
        scores.append(kernel[:, ix].mean(1) / norm)
    return np.stack(scores, 1)


def analyze(root):
    root = Path(root)
    rows = [json.loads(s) for s in (root / "outputs.jsonl").read_text().splitlines()]
    data = np.load(root / "features.npz")
    ids, w, acts = data["expert_ids"], data["weights"], data["activations"].astype(np.float64)
    assert len(rows) == len(ids) == 640, "Incomplete pilot is not a full evaluation"
    y = np.array([r["op"] for r in rows])
    groups = np.array([r["group"] for r in rows])
    train = np.array([r["role"] == "fit" for r in rows])
    test = np.array([r["role"] == "test" for r in rows])
    assert not set(groups[train]) & set(groups[test])
    routing = np.zeros((len(rows), 48, 128), np.float32)
    np.put_along_axis(routing, ids.astype(int), w, axis=2)
    routing = routing.reshape(len(rows), -1)
    route_scores = score_fit(feature_fit(routing[train], y[train]), routing)
    paths = path_kernel(ids)
    path_scores = path_predict(paths, train, y)
    neuron_scores, mod_scores = np.zeros((len(rows),4)), np.zeros((len(rows),4))
    random_module_scores = [np.zeros((len(rows),4)) for _ in range(5)]
    counts = np.zeros(len(rows), int)
    coverage, selection, cluster_records, availability = [], {}, {}, []
    for sl, layer in enumerate(LAYERS):
        for expert in range(128):
            row_ix, slot = np.where(ids[:, layer] == expert)
            fit_here = train[row_ix]
            labels = y[row_ix[fit_here]]
            class_counts = np.bincount(labels, minlength=4)
            if class_counts.min() < 4:
                continue
            x = acts[row_ix, sl, slot]
            xfit = x[fit_here]
            expert_neuron_scores = score_fit(feature_fit(xfit, labels), x)
            neuron_scores[row_ix] += expert_neuron_scores
            a = np.abs(xfit)
            patterns = ((a-a.mean(0)) / np.maximum(a.std(0), 1e-4)).T
            clusters = spherical_kmeans(patterns, seed=SEED+layer*128+expert)
            xm = module_features(x, clusters)
            expert_module_scores = score_fit(feature_fit(xm[fit_here], labels), xm)
            mod_scores[row_ix] += expert_module_scores
            for partition_seed in range(5):
                rng = np.random.default_rng(SEED+partition_seed*100003+layer*128+expert)
                random_labels = rng.permutation(np.repeat(np.arange(8),96))
                xr = module_features(x,random_labels)
                random_module_scores[partition_seed][row_ix] += score_fit(feature_fit(xr[fit_here],labels),xr)
            counts[row_ix] += 1
            observed = np.zeros(len(rows), float); observed[row_ix] = 1
            availability.append(observed)
            key = f"{layer+1}:{expert}"
            coverage.append(dict(layer=layer+1, expert=expert, fit_counts=class_counts.tolist(),
                test_count=int(test[row_ix].sum()),
                always_present_in_fit=bool(class_counts.sum()==train.sum()),
                neuron_test_accuracy=grouped_ci(
                    (expert_neuron_scores.argmax(1)==y[row_ix])[test[row_ix]],groups[row_ix[test[row_ix]]]),
                module_test_accuracy=grouped_ci(
                    (expert_module_scores.argmax(1)==y[row_ix])[test[row_ix]],groups[row_ix[test[row_ix]]])))
            cluster_records[key] = dict(labels=clusters.tolist(),
                 sizes=np.bincount(clusters, minlength=8).tolist(), train_rows=row_ix[fit_here].tolist())
            if layer == 31:
                random_channels = {}
                for seed in range(5):
                    rng = np.random.default_rng(SEED+seed*100003+expert)
                    random_channels[str(seed)] = rng.choice(768,16,replace=False).tolist()
                selection[str(expert)] = dict(
                    task=module_channels(xfit, labels, clusters),
                    magnitude=np.argsort(-np.abs(xfit).mean(0),kind="stable")[:16].tolist(),
                    random=random_channels, fit_counts=class_counts.tolist())
    dump(root / "frozen_intervention_selection.json", dict(layer=32, gain=.5, count_per_expert=16,
         fit_row_ids=[rows[i]["id"] for i in np.flatnonzero(train)], experts=selection))
    dump(root / "neuron_clusters.json", cluster_records)
    covered = counts > 0
    neuron_scores /= np.maximum(counts[:,None],1)
    mod_scores /= np.maximum(counts[:,None],1)
    all_scores = dict(routing=route_scores, ordered_path=path_scores,
                      conditional_neurons=neuron_scores, conditional_modules=mod_scores)
    for i,scores in enumerate(random_module_scores):
        all_scores[f"conditional_random_modules_{i}"] = scores/np.maximum(counts[:,None],1)
    if availability:
        availability = np.stack(availability,axis=1)
        all_scores["eligible_expert_presence_only"] = score_fit(feature_fit(availability[train],y[train]),availability)
    probe_results = {}
    predicted = {}
    for name, score in all_scores.items():
        pred = score.argmax(1)
        predicted[name] = pred
        use = test & (covered if name.startswith("conditional") else True)
        probe_results[name] = dict(
            full_heldout=grouped_ci((pred==y)[use], groups[use]),
            common_coverage_subset=grouped_ci((pred==y)[test & covered], groups[test & covered]),
            confusion=[[int(((y==i)&(pred==j)&use).sum()) for j in range(4)] for i in range(4)])
    differences = {}
    for name in ("conditional_neurons","conditional_modules"):
        use = test & covered
        diff = (predicted[name]==y).astype(int) - (predicted["routing"]==y).astype(int)
        differences[name+"_minus_routing_accuracy"] = grouped_ci(diff[use],groups[use])
    random_acc=np.stack([(predicted[f"conditional_random_modules_{i}"]==y).astype(float) for i in range(5)]).mean(0)
    use=test&covered
    differences["clustered_minus_random_modules_accuracy"]=grouped_ci(
        (predicted["conditional_modules"]==y).astype(float)[use]-random_acc[use],groups[use])

    # Descriptive within-pair similarity. No zero-filled neuron vectors.
    route_unit = unit(routing)
    lookup = {(r["group"],r["op"],r["variant"]): i for i,r in enumerate(rows)}
    similarities = []
    for group in range(40):
        for relation in ("same_op_changed_prompt","same_prompt_changed_op"):
            pairings = []
            if relation.startswith("same_op"):
                pairings = [(lookup[group,o,v1],lookup[group,o,v2]) for o in range(4)
                            for v1,v2 in itertools.combinations(range(4),2)]
            else:
                pairings = [(lookup[group,o1,v],lookup[group,o2,v]) for v in range(4)
                            for o1,o2 in itertools.combinations(range(4),2)]
            for i,j in pairings:
                cosines, jaccards, shared = [], [], 0
                for sl,layer in enumerate(LAYERS):
                    ei,ej = ids[i,layer],ids[j,layer]
                    common = np.intersect1d(ei,ej)
                    shared += len(common)
                    for e in common:
                        ai=acts[i,sl,int(np.flatnonzero(ei==e)[0])]
                        aj=acts[j,sl,int(np.flatnonzero(ej==e)[0])]
                        cosines.append(float(unit(ai) @ unit(aj)))
                        ti=np.argsort(-np.abs(ai),kind="stable")[:10]
                        tj=np.argsort(-np.abs(aj),kind="stable")[:10]
                        inter=len(np.intersect1d(ti,tj))
                        jaccards.append(inter/(20-inter))
                similarities.append(dict(group=group, relation=relation,
                    i=rows[i]["id"],j=rows[j]["id"], same_answer=rows[i]["answer"]==rows[j]["answer"],
                    routing_cosine=float(route_unit[i] @ route_unit[j]),
                    ordered_path_agreement=float(paths[i,j]), shared_expert_count=shared,
                    conditional_neuron_cosine=float(np.mean(cosines)) if cosines else None,
                    conditional_top10_jaccard=float(np.mean(jaccards)) if jaccards else None))
    dump(root / "paired_similarities.json", similarities)
    similarity_summary = {}
    for subset in ("all","same_answer"):
        for relation in ("same_op_changed_prompt","same_prompt_changed_op"):
            ss=[s for s in similarities if s["group"]>=20 and s["relation"]==relation
                and (subset=="all" or s["same_answer"])]
            similarity_summary[f"{subset}/{relation}"] = {
                key: grouped_ci([s[key] if s[key] is not None else np.nan for s in ss], [s["group"] for s in ss])
                for key in ("routing_cosine","ordered_path_agreement","shared_expert_count",
                            "conditional_neuron_cosine","conditional_top10_jaccard")}
    quality={}
    for op in range(4):
        for variant in range(4):
            rr=[r for r in rows if r["op"]==op and r["variant"]==variant]
            quality[f"{op}:{variant}"]=dict(n=len(rr),correct=sum(r["baseline"]["correct"] for r in rr),
                     valid_digit=sum(r["baseline"]["valid_digit"] for r in rr))
    report=dict(n=len(rows),fit_n=int(train.sum()),test_n=int(test.sum()),
         baseline_correct=sum(r["baseline"]["correct"] for r in rows), quality_by_op_variant=quality,
         eligible_experts=coverage, coverage_test=int((test&covered).sum()),
         mean_eligible_experts_per_test_row=float(counts[test].mean()), probes=probe_results,
         probe_differences=differences, similarities=similarity_summary,
         limitations=["Only one probe position, model and simple arithmetic task family",
                      "Language is represented in both splits, not unseen-language evaluation",
                      "Expert eligibility is observational conditioning, not randomized routing",
                      "Input operation words and predicted answer remain possible explanations",
                      "No inference speed measurement, no weight/model training"])
    dump(root / "analysis.json", report)
    np.savez_compressed(root/"probe_scores.npz",**all_scores,labels=y,groups=groups,fit=train,test=test,covered=covered)
    print(json.dumps({k:report[k] for k in ("n","baseline_correct","coverage_test","mean_eligible_experts_per_test_row","probes")},indent=2))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(); parser.add_argument("root")
    analyze(parser.parse_args().root)
