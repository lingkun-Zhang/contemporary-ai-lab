"""Evaluate adaptive decoding against frozen baselines, preserving sentence and seed pairing."""
import csv
import gc
import math
from functools import lru_cache
from itertools import product
from pathlib import Path
from statistics import fmean, stdev

import numpy as np
import torch
from rouge_score.rouge_scorer import RougeScorer
from sacrebleu.metrics import BLEU

from tools.evaluate import bert_f1, MODEL, SHA256, WEIGHTS
from .attention_lag import adjacent_word
from .closing_summary import holm
from .data import ROOT, tokenizer, load_pairs, bpe_hash
from .diagnostics import repeated_phrase
from .final8 import (OUT as OLD, SEEDS, METRICS, DECODE, SPLITS, digest, read, rows_at,
                     dump, save_csv, check_output)
from .experiment_io import sign_p

OUT=ROOT/"results/closing/adaptive"
METHODS=("native","dedup","hard","fixed","adaptive")
VARIANTS=("B","S")
CONTRASTS=(("adaptive","native"),("dedup","native"),("hard","native"),("fixed","native"),
           ("adaptive","hard"),("adaptive","dedup"),("adaptive","fixed"))
COUNTS=("adjacent","repeated","truncated","empty","changed","changed_clean","fixed","introduced",
        "better","worse","tied","changed_clean_worse","changed_clean_better")
FIELDS=(*METRICS,"length_ratio_13a",*COUNTS,"adjacent_rate","changed_rate")
CHANGES=("split","variant","decoder","method","seed","line","de","reference","baseline","revised",
         "old_f1","new_f1","delta_f1","old_adjacent","new_adjacent","old_rouge","new_rouge",
         "old_ended","new_ended")
F1_EPS=1e-6
RESAMPLES=3000
RNG_SEED=20261220
BLEU4=BLEU()
ROUGE=RougeScorer(["rougeL"])


def source():
    """Verify the previous scoring index, the design and the unmodified data splits."""
    plan=read(OUT/"design.json")
    for key,items in (("seeds",SEEDS),("methods",METHODS),("variants",VARIANTS),
                      ("splits",SPLITS),("decoders",DECODE)):
        assert sorted(plan[key])==sorted(items),key
    assert digest(OLD/"design.json")==read(OLD/"started.json")["design_sha"]
    assert digest(OLD/"design.json")==plan["prior"]
    assert digest(ROOT/"nmt/closing_adaptive.py")==plan["source"]
    assert digest(ROOT/"nmt/adaptive_decode.py")==plan["policy"]
    assert digest(OLD/"scores.csv")==read(OLD/"scores.json")["scores_sha256"]
    design=read(OLD/"design.json")
    assert bpe_hash()==design["tokenizer"]
    for split in SPLITS:
        assert digest(ROOT/"data/multi30k"/(split+".jsonl"))==design["split_hashes"][split]
    with (OLD/"scores.csv").open(encoding="utf-8-sig",newline="") as stream:
        index={(r["split"],r["run"],r["decode"]):r for r in csv.DictReader(stream)}
    assert len(index)==96
    return digest(OUT/"design.json"),design,index


def fetch(split,v,decoder,seed,pairs,plan,design,index):
    run=v+str(seed)
    dest=OUT/split/run/decoder
    marker=read(dest/"complete.json")
    assert marker["plan"]==plan
    assert (marker["split"],marker["run"],marker["decoder"],marker["n"])==(split,run,decoder,len(pairs))
    assert set(marker["hashes"])==set(METHODS)
    assert digest(dest/"traces.json")==marker["traces"]
    original=OLD/split/run/decoder
    item=index[split,run,decoder]
    assert marker["weights"]==item["weights"]==design["models"][run]["weights"]
    assert marker["baseline"]==item["sha256"]
    assert item["backbone"]==MODEL and int(item["count"])==len(pairs)==SPLITS[split]
    assert item["sha256"]==digest(original/"predictions.jsonl")
    assert item["f1_sha256"]==digest(original/"f1.json")
    rows=rows_at(original)
    check_output(rows,pairs)
    base_f1=read(original/"f1.json")
    assert len(base_f1)==len(rows) and all(math.isfinite(x) for x in base_f1)
    assert abs(fmean(base_f1)-float(item["BERTScore_F1"]))<1e-6
    variants={}
    for method in METHODS:
        folder=dest/method
        assert marker["hashes"][method]==digest(folder/"predictions.jsonl")
        trial=rows_at(folder)
        check_output(trial,pairs)
        if method=="native":
            assert rows==trial,(split,run,decoder)
            hits={r["line"] for r in rows if adjacent_word(r["hypothesis"])}
            traces=read(dest/"traces.json")
            assert marker["hits"]==len(traces)==len(hits)
            assert hits=={r["line"] for r in traces}
        else:
            assert all(r==s or r["line"] in hits for r,s in zip(rows,trial,strict=True))
        # Share identical rows in memory across methods.
        variants[method]=[old if old==new else new for old,new in zip(rows,trial,strict=True)]
    return variants,base_f1,item


def changed_pairs(groups):
    return sorted({(new["hypothesis"],new["reference"]) for variants,_,_ in groups.values()
                   for k,rows in variants.items() if k!="native"
                   for old,new in zip(variants["native"],rows,strict=True)
                   if new["hypothesis"]!=old["hypothesis"]})


def score_bert(pairs):
    """Always use the archived offline BERTScore spec. Only batch size can fall back."""
    if not pairs:
        return [],0
    hyp,ref=zip(*pairs,strict=True)
    try:
        score=bert_f1(list(hyp),list(ref))
        return score.cpu().tolist(),64
    except torch.cuda.OutOfMemoryError:
        pass
    gc.collect()
    torch.cuda.empty_cache()
    from bert_score import score as bert_score
    from bert_score.utils import model2layers
    assert digest(WEIGHTS/"pytorch_model.bin")==SHA256
    vals=bert_score(list(hyp),list(ref),model_type=str(WEIGHTS),
                    num_layers=model2layers[MODEL],lang="en",batch_size=8)[2]
    return vals.cpu().tolist(),8


def scoring_cache(pairs,plan):
    cache=OUT/"scored_changes.json"
    identity=dict(plan=plan,backbone=MODEL,weights=SHA256,pairs=[list(x) for x in pairs])
    if cache.exists():
        saved=read(cache)
        assert all(saved[k]==v for k,v in identity.items())
        values,batch=saved["values"],saved["batch"]
    else:
        values,batch=score_bert(pairs)
        assert all(math.isfinite(x) for x in values)
        dump(cache,dict(**identity,batch=batch,values=values))
    assert len(values)==len(pairs) and all(math.isfinite(x) for x in values)
    return dict(zip(pairs,values,strict=True)),batch


@lru_cache(maxsize=85000)
def sentence(hyp,gold):
    """Return clipped 1-4 gram counts, not sentence BLEU."""
    result=BLEU4.corpus_score([hyp],[[gold]])
    sufficient=(result.sys_len,result.ref_len,*result.counts,*result.totals)
    return sufficient,ROUGE.score(gold,hyp)["rougeL"].fmeasure,adjacent_word(hyp),bool(repeated_phrase(hyp))


def corpus(counts):
    totals=counts.sum(0).tolist()
    sys,ref=totals[:2]
    result={}
    for n in (1,2,4):
        value=BLEU.compute_bleu(totals[2:2+n],totals[6:6+n],sys,ref,
                                smooth_method="exp",max_ngram_order=n)
        result[f"BLEU-{n}"]=value.score
    return dict(**result,length_ratio_13a=sys/ref)


def compare(identity,rows,native,native_f1,updated):
    """New BERTScore values are needed only when the hypothesis text changes."""
    events=[]
    n=len(rows)
    freq={k:0 for k in COUNTS}
    all_f1,rouge,all_counts=[],[],[]
    for new,old,original in zip(rows,native,native_f1,strict=True):
        hyp,gold,baseline=new["hypothesis"],new["reference"],old["hypothesis"]
        assert new["line"]==old["line"] and gold==old["reference"] and new["de"]==old["de"]
        counts,r,adj,rep=sentence(hyp,gold)
        all_counts.append(counts)
        rouge.append(r)
        freq["adjacent"]+=int(adj)
        freq["repeated"]+=int(rep)
        freq["truncated"]+=int(not new["ended"])
        freq["empty"]+=int(not hyp.strip())
        if hyp==baseline:
            all_f1.append(original)
            continue
        _,r0,old_adj,_=sentence(baseline,gold)
        cur=updated[hyp,gold]
        delta=cur-original
        all_f1.append(cur)
        freq["changed"]+=1
        freq["changed_clean"]+=int(not old_adj)
        freq["fixed"]+=int(old_adj and not adj)
        freq["introduced"]+=int(adj and not old_adj)
        verdict="better" if delta>F1_EPS else "worse" if delta < -F1_EPS else "tied"
        freq[verdict]+=1
        if not old_adj and verdict!="tied":
            freq["changed_clean_"+verdict]+=1
        events.append(dict(**identity,line=new["line"],de=new["de"],reference=gold,
                           baseline=baseline,revised=hyp,old_f1=original,new_f1=cur,delta_f1=delta,
                           old_adjacent=old_adj,new_adjacent=adj,old_rouge=r0,new_rouge=r,
                           old_ended=old["ended"],new_ended=new["ended"]))
    assert freq["changed"]==freq["better"]+freq["worse"]+freq["tied"]==len(events)
    counts=np.asarray(all_counts,dtype=np.int64)
    assert counts.shape==(n,10)
    item=dict(**identity,n=n,**corpus(counts),BERTScore_F1=fmean(all_f1),
              **freq,adjacent_rate=freq["adjacent"]/n,changed_rate=freq["changed"]/n)
    item["ROUGE-L_F1"]=fmean(rouge)
    return item,events,counts,all_f1


def joint_ci(counts,resamples=RESAMPLES,seed=RNG_SEED):
    """95% descriptive interval. Draw common sentence and seed indices for both methods."""
    x=np.asarray(counts,dtype=np.float64)
    assert x.ndim==4 and x.shape[0]==2 and x.shape[-1]==10
    _,ns,n,_=x.shape
    rng=np.random.default_rng(seed)
    sent=rng.multinomial(n,np.full(n,1/n),size=resamples).astype(np.float64)
    weights=rng.multinomial(ns,np.full(ns,1/ns),size=resamples)/ns
    # Explicit contraction keeps this small bootstrap independent of BLAS threading.
    totals=np.einsum("in,vsnf->ivsf",sent,x,optimize=False)
    assert np.all(totals>0),"Bootstrap groups require nonzero 1-4 gram counts"
    brevity=np.minimum(0.,1-totals[...,1]/totals[...,0])
    mean_log=np.log(totals[...,2:6]/totals[...,6:10]).mean(-1)
    scores=100*np.exp(brevity+mean_log)
    delta=((scores[:,0]-scores[:,1])*weights).sum(axis=1)
    return np.quantile(delta,[.025,.975]).tolist()


def aggregate(rows,primary_counts):
    by={(r["split"],r["variant"],r["decoder"],r["method"],r["seed"]):r for r in rows}
    assert len(by)==len(rows)==len(SPLITS)*len(VARIANTS)*len(DECODE)*len(METHODS)*len(SEEDS)
    means,paired,tests=[],[],[]
    for sp,v,decoder in product(SPLITS,VARIANTS,DECODE):
        group=dict(split=sp,variant=v,decoder=decoder)
        data={k:[by[sp,v,decoder,k,s] for s in SEEDS] for k in METHODS}
        for k,values in data.items():
            assert all(row["n"]==SPLITS[sp] for row in values)
            row=dict(**group,method=k,seeds=len(SEEDS),n=SPLITS[sp],n_total=len(SEEDS)*SPLITS[sp])
            for name in FIELDS:
                vals=[r[name] for r in values]
                row[name]=fmean(vals)
                row[name+"_sd"]=stdev(vals)
                if name in COUNTS:
                    row[name+"_total"]=sum(vals)
            means.append(row)
        for new,old in CONTRASTS:
            for metric in FIELDS:
                diff=[x[metric]-y[metric] for x,y in zip(data[new],data[old],strict=True)]
                primary=(sp,v,new,old,metric)==("test","S","adaptive","native","BLEU-4")
                pos=sum(d>1e-12 for d in diff)
                neg=sum(d < -1e-12 for d in diff)
                row=dict(**group,method=new,base_method=old,metric=metric,
                         mean=fmean(diff),sd=stdev(diff),increases=pos,decreases=neg,
                         ties=len(diff)-pos-neg,primary=primary,p_sign=sign_p(diff) if primary else "",
                         p_holm="",joint_lo="",joint_hi="",**{f"s{s}":d for s,d in zip(SEEDS,diff)})
                if primary:
                    counts=[[primary_counts[decoder,k,s] for s in SEEDS] for k in (new,old)]
                    row["joint_lo"],row["joint_hi"]=joint_ci(counts)
                    tests.append(row)
                paired.append(row)
    assert len(tests)==2
    holm(tests)
    return means,paired,tests


def main():
    torch.set_num_threads(3)
    plan,design,index=source()
    sp=tokenizer()
    groups={}
    for split in SPLITS:
        pairs=load_pairs(sp,split)
        for v,d,s in product(VARIANTS,DECODE,SEEDS):
            groups[split,v,d,s]=fetch(split,v,d,s,pairs,plan,design,index)
    inputs=changed_pairs(groups)
    print(f"Verified {len(groups)} native runs, {len(inputs)} distinct changed pairs to score.",flush=True)
    scored,batch=scoring_cache(inputs,plan)
    print("BERTScore complete. Rebuilding corpus scores.",flush=True)
    by_seed,changes,primary_counts=[],[],{}
    f1_hashes={}
    max_errors={k:0. for k in METRICS}
    for (split,v,d,s),(arms,baseline,ref) in groups.items():
        num_adj=None
        for name,rows in arms.items():
            identity=dict(split=split,variant=v,decoder=d,method=name,seed=s)
            result,examples,counts,f1=compare(identity,rows,arms["native"],baseline,scored)
            if name=="native":
                for k in METRICS:
                    err=abs(result[k]-float(ref[k]))
                    assert err < (1e-6 if k=="BERTScore_F1" else 1e-8),(identity,k,err)
                    max_errors[k]=max(max_errors[k],err)
                for k in ("truncated","empty","repeated","length_ratio_13a"):
                    assert abs(result[k]-float(ref[k]))<1e-10,(identity,k)
                num_adj=result["adjacent"]
            assert num_adj-result["fixed"]+result["introduced"]==result["adjacent"]
            if split=="test" and v=="S" and name in ("native","adaptive"):
                primary_counts[d,name,s]=counts
            path=OUT/split/(v+str(s))/d/name/"f1.json"
            dump(path,f1)
            f1_hashes[path.relative_to(OUT).as_posix()]=digest(path)
            by_seed.append(result)
            changes.extend(examples)
    means,paired,tests=aggregate(by_seed,primary_counts)
    files={"by_seed":by_seed,"summary":means,"paired":paired,"changes":changes}
    for name,items in files.items():
        file=OUT/(name+".csv")
        if items:
            save_csv(file,items)
        else:
            assert name=="changes"
            with file.open("w",encoding="utf8",newline="") as f:
                csv.writer(f).writerow(CHANGES)
    audit=dict(plan=plan,script=digest(Path(__file__)),prior_scores=digest(OLD/"scores.csv"),
               old_groups=len(groups),old_predictions=sum(x["n"] for x in by_seed if x["method"]=="native"),
               groups=len(by_seed),predictions=sum(x["n"] for x in by_seed),
               baseline_max_abs_errors=max_errors,changed=len(changes),unique_bert_pairs=len(inputs),
               backbone=MODEL,weights_sha256=SHA256,batch_size=batch,primary=tests,
               seeds=list(SEEDS),resamples=RESAMPLES,rng=RNG_SEED,
               comparison="Paired new minus base. Only two test S adaptive-vs-native BLEU-4 tests "
                          "have exact two-sided seed sign p-values (ties excluded), Holm-adjusted jointly. "
                          "95% unadjusted percentile intervals resample shared sentence and seed indices. "
                          "Other comparisons descriptive. Test sentences were previously evaluated.",
               metrics="Five scores average eight seeds equally, with corpus BLEU per seed. "
                       "BERTScore F1 values for unchanged rows are archived. Changed (hyp,ref) pairs "
                       "are scored once with the same frozen offline scorer. Arithmetic uses float64. "
                       "Better and worse count changed rows by sentence BERTScore, tie tolerance 1e-6. "
                       "Fixed/introduced refer to whole sentences losing/gaining any adjacent word repeat. "
                       "Changed_clean means a change to text previously free of adjacent repeats. "
                       "Repeated counts 1-4 word units repeated at least three times. Rates are fractions.",
               per_row_f1=f1_hashes,cache=digest(OUT/"scored_changes.json"),
               hashes={k+".csv":digest(OUT/(k+".csv")) for k in files})
    dump(OUT/"audit.json",audit)
    print(f"Cross-checked {audit['old_predictions']} native sentences, {len(changes)} text changes.")
    for r in tests:
        print(r["decoder"],"adaptive-native BLEU-4",r["mean"],r["joint_lo"],r["joint_hi"],"Holm",r["p_holm"])


if __name__=="__main__":
    main()
