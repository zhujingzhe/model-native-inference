"""Frozen readouts for the lexical-control experiment; CPU only."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np

from tasks import SEED
BASE=Path(__file__).resolve().parent.parent/"moe_module_probe_20261012"
sys.path.insert(0,str(BASE))
from analyze import unit, spherical_kmeans, module_features, path_kernel

LAYERS=[23,31,39]


def dump(path,obj):
    Path(path).write_text(json.dumps(obj,ensure_ascii=False,indent=2)+"\n")


def clustered(values,groups,accuracy=False):
    values=np.asarray(values,float); groups=np.asarray(groups)
    good=np.isfinite(values); unique=np.unique(groups[good])
    if not len(unique):
        return dict(n=0,groups=0,mean=None,ci95=None)
    means=np.array([values[good&(groups==g)].mean() for g in unique])
    rng=np.random.default_rng(SEED)
    boot=means[rng.integers(len(means),size=(2000,len(means)))].mean(1)
    result=dict(n=int(good.sum()),groups=len(unique),mean=float(means.mean()),
                ci95=np.quantile(boot,[.025,.975]).tolist())
    if accuracy and len(unique)<=12:
        signs=2*((np.arange(2**len(unique))[:,None]>>np.arange(len(unique)))&1)-1
        null=.5+(signs*(means-.5)).mean(1)
        result["group_swap_one_sided_p"]=float((null>=means.mean()-1e-12).mean())
    return result


def standardize(train,x):
    mean=train.mean(0); scale=np.maximum(train.std(0),1e-4)
    return unit((train-mean)/scale),unit((x-mean)/scale)


def centroid_scores(xfit,labels,x):
    zfit,z=standardize(xfit,x)
    means=unit(np.stack([zfit[labels==c].mean(0) for c in range(2)]))
    return z@means.T


def route_models(x,train,labels):
    fit,z=standardize(x[train],x)
    scores=centroid_scores(x[train],labels[train],x)
    nearest=labels[train][(z@fit.T).argmax(1)]
    distances=np.maximum(2-2*fit@fit.T,0)
    bandwidth=float(np.median(distances[distances>1e-10]))
    kernel=np.exp(-distances/max(bandwidth,1e-8))
    targets=np.eye(2)[labels[train]]
    coefficients=np.linalg.solve(kernel+.01*np.eye(len(fit)),targets)
    test_kernel=np.exp(-np.maximum(2-2*z@fit.T,0)/max(bandwidth,1e-8))
    return dict(routing_centroid=scores,routing_1nn=np.eye(2)[nearest],routing_rbf=test_kernel@coefficients),bandwidth


def bag_features(rows):
    vocab=sorted({t for row in rows for t in row["input_ids"]})
    lookup={t:i for i,t in enumerate(vocab)}
    x=np.zeros((len(rows),len(vocab)))
    for i,row in enumerate(rows):
        for t,count in Counter(row["input_ids"]).items():
            x[i,lookup[t]]=count
    return x


def path_scores(kernel,train,labels):
    scores=[]
    for c in range(2):
        ix=np.flatnonzero(train&(labels==c))
        norm=np.sqrt(max(kernel[np.ix_(ix,ix)].mean(),1e-8))
        scores.append(kernel[:,ix].mean(1)/norm)
    return np.stack(scores,1)


def analyze(root):
    root=Path(root)
    rows=[json.loads(line) for line in (root/"outputs.jsonl").read_text().splitlines()]
    data=np.load(root/"features.npz")
    ids,w,acts=data["expert_ids"],data["weights"],data["activations"].astype(float)
    assert len(rows)==len(ids)==320
    y=np.array([r["label"] for r in rows]); groups=np.array([r["group"] for r in rows])
    variants=np.array([r["variant"] for r in rows])
    train=np.array([r["role"]=="fit" for r in rows]); test=np.array([r["role"]=="test" for r in rows])
    lookup={(r["group"],r["case"],r["order"],r["query"],r["variant"]):i for i,r in enumerate(rows)}
    bags=bag_features(rows)
    for i,r in enumerate(rows):
        j=lookup[r["group"],r["case"],1-r["order"],r["query"],r["variant"]]
        assert np.array_equal(bags[i],bags[j]) and y[i]!=y[j]
    routing=np.zeros((len(rows),48,128),float)
    np.put_along_axis(routing,ids.astype(int),w,axis=2)
    routing=routing.reshape(len(rows),-1)
    all_scores,bandwidth=route_models(routing,train,y)
    all_scores["token_bag"]=centroid_scores(bags[train],y[train],bags)
    answer=np.eye(10)[[r["answer"] for r in rows]]
    all_scores["gold_answer_only"]=centroid_scores(answer[train],y[train],answer)
    paths=path_kernel(ids)
    all_scores["ordered_path"]=path_scores(paths,train,y)

    counts=np.zeros(len(rows),int)
    conditional=dict(conditional_neurons=np.zeros((len(rows),2)),conditional_modules=np.zeros((len(rows),2)))
    for seed in range(5):
        conditional[f"conditional_random_{seed}"]=np.zeros((len(rows),2))
    layer_scores={l:dict(neurons=np.zeros((len(rows),2)),modules=np.zeros((len(rows),2)),count=np.zeros(len(rows),int)) for l in LAYERS}
    coverage=[]; clusters_saved={}; presence=[]
    for sl,layer in enumerate(LAYERS):
        for expert in range(128):
            ix,slot=np.where(ids[:,layer]==expert)
            local_train=train[ix]
            labels=y[ix[local_train]]
            numbers=np.bincount(labels,minlength=2)
            if numbers.min()<4:
                continue
            x=acts[ix,sl,slot]; fit=x[local_train]
            raw_scores=centroid_scores(fit,labels,x)
            a=np.abs(fit)
            patterns=((a-a.mean(0))/np.maximum(a.std(0),1e-4)).T
            clusters=spherical_kmeans(patterns,seed=SEED+layer*128+expert)
            m=module_features(x,clusters)
            ms=centroid_scores(m[local_train],labels,m)
            conditional["conditional_neurons"][ix]+=raw_scores
            conditional["conditional_modules"][ix]+=ms
            for seed in range(5):
                rng=np.random.default_rng(SEED+seed*100003+layer*128+expert)
                random_clusters=rng.permutation(np.repeat(np.arange(8),96))
                random_features=module_features(x,random_clusters)
                conditional[f"conditional_random_{seed}"][ix]+=centroid_scores(random_features[local_train],labels,random_features)
            counts[ix]+=1
            layer_scores[layer]["count"][ix]+=1
            layer_scores[layer]["neurons"][ix]+=raw_scores
            layer_scores[layer]["modules"][ix]+=ms
            p=np.zeros(len(rows));p[ix]=1;presence.append(p)
            tt=test[ix]
            coverage.append(dict(layer=layer+1,expert=expert,fit_counts=numbers.tolist(),test_count=int(tt.sum()),
                 always_selected_in_fit=bool(local_train.sum()==train.sum()),
                 neurons=clustered((raw_scores.argmax(1)==y[ix])[tt],groups[ix[tt]],True),
                 modules=clustered((ms.argmax(1)==y[ix])[tt],groups[ix[tt]],True)))
            clusters_saved[f"{layer+1}:{expert}"]=dict(labels=clusters.tolist(),
                sizes=np.bincount(clusters,minlength=8).tolist(),fit_ids=[rows[i]["id"] for i in ix[local_train]])
    covered=counts>0
    for name,scores in conditional.items():
        all_scores[name]=scores/np.maximum(counts[:,None],1)
    if presence:
        p=np.stack(presence,axis=1)
        all_scores["expert_presence"]=centroid_scores(p[train],y[train],p)
    splits=dict(discovery_fit=train,
                primary_test=test,
                heldout_program_english=(groups>=10)&(variants==0),
                discovery_program_chinese=(groups<10)&(variants==1))
    predictions={name:s.argmax(1) for name,s in all_scores.items()}
    results={}
    for name,pred in predictions.items():
        result={}
        for split,mask in splits.items():
            use=mask&(covered if name.startswith("conditional") else True)
            result[split]=clustered((pred==y)[use],groups[use],accuracy=split!="discovery_fit")
            result[split]["confusion"]=[[int((use&(y==i)&(pred==j)).sum()) for j in range(2)] for i in range(2)]
            if split=="primary_test":
                result["primary_common_coverage"]=clustered((pred==y)[mask&covered],groups[mask&covered],True)
        results[name]=result
    # Exact balanced controls must remain at chance on the full primary test.
    assert results["token_bag"]["primary_test"]["mean"]==.5
    assert results["gold_answer_only"]["primary_test"]["mean"]==.5
    use=test&covered
    module_correct=(predictions["conditional_modules"]==y).astype(float)
    route_correct=(predictions["routing_rbf"]==y).astype(float)
    random_correct=np.stack([(predictions[f"conditional_random_{i}"]==y).astype(float) for i in range(5)]).mean(0)
    differences=dict(module_minus_prespecified_rbf=clustered((module_correct-route_correct)[use],groups[use]),
                     module_minus_five_random_mean=clustered((module_correct-random_correct)[use],groups[use]))
    layer_results={}
    for layer,record in layer_scores.items():
        use=test&(record["count"]>0)
        layer_results[str(layer+1)]={name:clustered((record[name].argmax(1)==y)[use],groups[use],True)
                                   for name in ("neurons","modules")}

    pairs=[]; route_unit=unit(routing)
    def add_pair(i,j,relation):
        cosines=[]; jac=[]; shared=0
        for sl,layer in enumerate(LAYERS):
            ei,ej=ids[i,layer],ids[j,layer]
            common=np.intersect1d(ei,ej);shared+=len(common)
            for e in common:
                ai=acts[i,sl,int(np.flatnonzero(ei==e)[0])]
                aj=acts[j,sl,int(np.flatnonzero(ej==e)[0])]
                cosines.append(float(unit(ai)@unit(aj)))
                ti=np.argsort(-np.abs(ai),kind="stable")[:10];tj=np.argsort(-np.abs(aj),kind="stable")[:10]
                overlap=len(np.intersect1d(ti,tj));jac.append(overlap/(20-overlap))
        pairs.append(dict(i=rows[i]["id"],j=rows[j]["id"],group=rows[i]["group"],relation=relation,
             same_label=bool(y[i]==y[j]),same_answer=rows[i]["answer"]==rows[j]["answer"],
             both_model_correct=rows[i]["baseline"]["correct"] and rows[j]["baseline"]["correct"],
             routing_cosine=float(route_unit[i]@route_unit[j]),path_agreement=float(paths[i,j]),
             shared_experts=shared,neuron_cosine=float(np.mean(cosines)) if cosines else None,
             top10_jaccard=float(np.mean(jac)) if jac else None))
    for group in range(10,20):
        for case in range(2):
            for order in range(2):
                for query in range(2):
                    add_pair(lookup[group,case,order,query,0],lookup[group,case,order,query,1],"same_program_change_language")
            for query in range(2):
                for variant in range(2):
                    add_pair(lookup[group,case,0,query,variant],lookup[group,case,1,query,variant],"same_token_bag_change_order")
    similarities={}
    for relation in sorted({p["relation"] for p in pairs}):
        selected=[p for p in pairs if p["relation"]==relation]
        similarities[relation]={key:clustered([np.nan if p[key] is None else p[key] for p in selected],
                                             [p["group"] for p in selected])
                               for key in ("routing_cosine","path_agreement","shared_experts","neuron_cosine","top10_jaccard")}
    quality={}
    for split,mask in splits.items():
        selected=[rows[i] for i in np.flatnonzero(mask)]
        quality[split]=dict(n=len(selected),correct=sum(r["baseline"]["correct"] for r in selected),
             valid_digit=sum(r["baseline"]["valid_digit"] for r in selected),
             accuracy=clustered([r["baseline"]["correct"] for r in selected],[r["group"] for r in selected]),
             gold_margin_mean=float(np.mean([r["baseline"]["gold_margin"] for r in selected])))
    paired_quality={}
    for relation in sorted({p["relation"] for p in pairs}):
        selected=[p for p in pairs if p["relation"]==relation]
        paired_quality[relation]=dict(n=len(selected),both_correct=sum(p["both_model_correct"] for p in selected))
    summary=dict(n=len(rows),fit_n=int(train.sum()),test_n=int(test.sum()),quality=quality,
                 coverage_test=int((test&covered).sum()),eligible_experts=coverage,
                 mean_eligible_experts_test=float(counts[test].mean()),routing_rbf_bandwidth=bandwidth,
                 probes=results,primary_differences=differences,per_layer=layer_results,
                 similarities=similarities,paired_quality=paired_quality,
                 caveats=["Only 10 held-out canonical skeletons and one model/probe position",
                          "All evaluation configurations fixed; no best-test-probe selection",
                          "Exact token bag control does not erase word order or all positional syntax cues",
                          "Representation readout is not causal necessity or inference acceleration"])
    dump(root/"analysis.json",summary);dump(root/"neuron_clusters.json",clusters_saved)
    dump(root/"paired_similarities.json",pairs)
    np.savez_compressed(root/"probe_scores.npz",**all_scores,labels=y,groups=groups,fit=train,test=test,covered=covered)
    print(json.dumps(dict(quality=quality,coverage_test=summary["coverage_test"],eligible_experts=len(coverage),
          primary_probes={k:v["primary_test"] for k,v in results.items()},differences=differences),indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root");analyze(p.parse_args().root)
