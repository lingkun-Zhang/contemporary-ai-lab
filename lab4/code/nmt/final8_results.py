"""Seed-paired evaluation with crossed sentence/seed resampling, no model selection."""
import csv
from itertools import product
import math
from statistics import fmean, stdev

import numpy as np
from rouge_score.rouge_scorer import RougeScorer
from sacrebleu.metrics import BLEU

from .diagnostics import write_csv
from .paired import sentence_counts
from .experiment_io import sign_p
from .final8 import OUT, digest, dump, rows_at, read, SEEDS, DECODE, SPLITS, VARIANTS, METRICS

CONTRASTS=(("S","B"),("S","C"),("C","B"))
REPLICATES=3000
RNG_SEED=20261220


def read_csv(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def save(name,items):
    write_csv(OUT/(name+".csv"),list(items[0]),items)


def compute_stats(totals,n):
    """Last axis is hyp len, ref len, matches 1-4, counts 1-4, summed ROUGE and BERT."""
    if np.any(totals[...,:10]<=0):
        raise ValueError("Zero n-gram totals: use exact SacreBLEU smoothing for small groups")
    bp=np.exp(np.minimum(0.,1.-totals[...,1]/totals[...,0]))
    lp=np.log(totals[...,2:6]/totals[...,6:10])
    bleus=[100.*bp*np.exp(lp[...,:order].mean(-1)) for order in (1,2,4)]
    return np.stack([*bleus,totals[...,10]/n,totals[...,11]/n],axis=-1)


def sentence_stats(split,mode,index):
    """Reconstruct all five point estimates directly from aligned predictions."""
    rouge=RougeScorer(["rougeL"])
    bleu=BLEU()
    gold=None
    groups=[]
    for v,s in product(VARIANTS,SEEDS):
        m=index[split,mode,v,s]
        dest=OUT/split/(v+str(s))/mode
        rows=rows_at(dest)
        assert m["sha256"]==digest(dest/"predictions.jsonl") and m["f1_sha256"]==digest(dest/"f1.json")
        reference=[(r["line"],r["de"],r["reference"]) for r in rows]
        if gold is None:
            gold=reference
        assert reference==gold and len(rows)==SPLITS[split]
        refs=[r["reference"] for r in rows]
        hyps=[r["hypothesis"] for r in rows]
        counts=sentence_counts(bleu,hyps,refs)
        scores=[rouge.score(r,h)["rougeL"].fmeasure for h,r in zip(hyps,refs,strict=True)]
        stats=np.column_stack((counts,scores,read(dest/"f1.json")))
        actual=compute_stats(stats.sum(0),len(rows))
        np.testing.assert_allclose(actual,[float(m[k]) for k in METRICS],rtol=0,atol=1e-6)
        groups.append(stats)
    return np.asarray(groups).reshape(len(VARIANTS),len(SEEDS),SPLITS[split],12)


def draws(stats,rng):
    """Shared indexes across models. Draw sentences and seeds as crossed factors."""
    nv,ns,n,q=stats.shape
    sent_weights=rng.multinomial(n,np.full(n,1/n),size=REPLICATES).astype(np.float64)
    seed_weights=rng.multinomial(ns,np.full(ns,1/ns),size=REPLICATES)/ns
    counts=(sent_weights@stats.transpose(2,0,1,3).reshape(n,-1)).reshape(REPLICATES,nv,ns,q)
    sample=compute_stats(counts,n)
    return (sample*seed_weights[:,None,:,None]).sum(2),sample.mean(2)


def paired_summary(values):
    assert len(values)==len(SEEDS) and all(math.isfinite(v) for v in values)
    return dict(mean=fmean(values),sd=stdev(values),positive=sum(x>1e-12 for x in values),
                negative=sum(x< -1e-12 for x in values),p_sign=sign_p(values),
                old3=fmean(values[:3]),additional5=fmean(values[3:]),
                **{f"s{s}":x for s,x in zip(SEEDS,values,strict=True)})


def main():
    assert read(OUT/"scores.json")["scores_sha256"]==digest(OUT/"scores.csv")
    raw=read_csv(OUT/"scores.csv")
    index={(r['split'],r['decode'],r['variant'],int(r['seed'])):r for r in raw}
    assert len(index)==len(raw)==96
    summary,contrasts,decoding=[],[],[]
    for split,mode in product(SPLITS,DECODE):
        stats=sentence_stats(split,mode,index)
        both,sent=draws(stats,np.random.default_rng(RNG_SEED))
        for v in VARIANTS:
            info=dict(split=split,decode=mode,variant=v,seeds=len(SEEDS),n=SPLITS[split])
            for k in METRICS:
                x=[float(index[split,mode,v,s][k]) for s in SEEDS]
                info[k]=fmean(x)
                info[k+"_sd"]=stdev(x)
                if mode=="beam4":
                    decoding.append(dict(split=split,variant=v,metric=k,**paired_summary(
                        [a-float(index[split,"greedy",v,s][k]) for s,a in zip(SEEDS,x)])))
            summary.append(info)
        for x,y in CONTRASTS:
            a,b=[VARIANTS.index(v) for v in (x,y)]
            for i,k in enumerate(METRICS):
                d=[float(index[split,mode,x,s][k])-float(index[split,mode,y,s][k]) for s in SEEDS]
                ci={}
                for method,values in (("joint",both),("sent",sent)):
                    lo,hi=np.quantile(values[:,a,i]-values[:,b,i],[.025,.975])
                    ci.update({method+"_lo":lo,method+"_hi":hi})
                contrasts.append(dict(split=split,decode=mode,contrast=x+"-"+y,metric=k,
                                      **paired_summary(d),**ci))
    save("summary",summary)
    save("contrasts",contrasts)
    save("decoding",decoding)
    primary,=[r for r in contrasts if (r["split"],r["decode"],r["contrast"],r["metric"])==
              ("test","beam4","S-B","BLEU-4")]
    dump(OUT/"performance.json",dict(primary=primary,resamples=REPLICATES,rng=RNG_SEED,
        metrics_verified=len(raw)*len(METRICS),primary_inference="Two-sided exact sign test on eight "
        "paired seed differences ignoring ties. Percentile intervals jointly resample sentences and seeds "
        "or sentences only. Same draws for all models, full corpus BLEU recomputed for every seed. "
        "Few seeds. Secondary tests are exploratory. Data reused from previous evaluation.",
        old3="17 29 43", additional5="101 151 201 251 301",decoding="beam4 minus greedy"))
    print("All 480 metric values verified. Summaries saved.",flush=True)


if __name__=="__main__":
    main()
