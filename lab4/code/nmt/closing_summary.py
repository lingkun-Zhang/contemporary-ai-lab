"""Aggregate matched perturbations on validation. No model inference."""
from collections import defaultdict
import csv
import gzip
import json
from pathlib import Path
from statistics import fmean, stdev

import numpy as np

from .closing_perturb import (ARMS, DOSES, MODELS, SEEDS, EOS, PAD, OUT, TOL,
                              ARCHIVE, digest, dump, read)
from .final8 import save_csv
from .experiment_io import sign_p

GROUPS={"spatial":("left","right"), "random":ARMS[3:]}
KEYS=("sample","variant","dose","arm")


def grouped(rows,keys):
    out=defaultdict(list)
    for r in rows:
        out[tuple(r[k] for k in keys)].append(r)
    return out


def collapse(rows):
    """Always score each arm first. Average control replicates within a seed."""
    keep=("sample","variant","dose","seed")
    augmented=list(rows)
    for ident,batch in grouped(rows,keep).items():
        arms={r["arm"]:r for r in batch}
        if ident[2]==0:
            assert set(arms)=={"native"}
            continue
        assert len(batch)==len(arms) and set(arms)==set(ARMS)
        for group,names in GROUPS.items():
            row=dict(zip(keep,ident),arm=group)
            for k in batch[0]:
                if k not in row:
                    row[k]=fmean(arms[name][k] for name in names)
            augmented.append(row)
    return augmented


def reduce_seeds(rows):
    records=[]
    for keys,batch in grouped(rows,KEYS).items():
        assert len(batch)==len(SEEDS) and {r['seed'] for r in batch}==set(SEEDS)
        record=dict(zip(KEYS,keys),seeds=len(batch))
        for k in batch[0]:
            if k not in KEYS and k!='seed':
                vals=[float(r[k]) for r in batch]
                record[k]=fmean(vals)
                record[k+"_sd"]=stdev(vals)
        records.append(record)
    return records


def holm(rows):
    ranked=sorted(rows,key=lambda x:x["p_sign"])
    running=0.
    for j,row in enumerate(ranked):
        running=min(1.,max(running,(len(rows)-j)*row["p_sign"]))
        row["p_holm"]=running


def effects(teacher,greedy):
    rows=[]
    primary=[]
    for data,field in ((teacher,"delta_nll"),(greedy,"bleu_loss")):
        for (sample,dose),batch in grouped(data,("sample","dose")).items():
            if not dose:
                continue
            lookup={(r['variant'],r['arm'],r['seed']):r[field] for r in batch}
            for term in ("lag","left","right","spatial","random","lag-spatial","lag-random"):
                first,_,second=term.partition("-")
                by_model={}
                for v in MODELS:
                    by_model[v]=[lookup[v,first,s]-(lookup[v,second,s] if second else 0.) for s in SEEDS]
                gaps=[float(y-x) for x,y in zip(by_model["B"],by_model["S"])]
                decision=(sample=="all" and dose==.25 and second!="")
                row=dict(sample=sample,dose=dose,measure=field,term=term,
                         B=fmean(by_model["B"]),S=fmean(by_model["S"]),gap_S_minus_B=fmean(gaps),
                         gap_sd=stdev(gaps),pos=sum(x>1e-12 for x in gaps),
                         neg=sum(x< -1e-12 for x in gaps),primary=decision,
                         p_sign=sign_p(gaps) if decision else "",p_holm="",
                         **{f"s{s}":x for s,x in zip(SEEDS,gaps)})
                rows.append(row)
                if decision:
                    primary.append(row)
    assert len(primary)==2
    holm(primary)
    return rows


def avg(x):
    return float(np.mean(x,dtype=np.float64))


def teacher_rows(seed,data):
    first=data['first']
    cap=data['cap']
    y=data['label']
    use=~first
    assert len(y)==15651 and first.sum()==1014 and (y==EOS).sum()==1014
    assert (y!=PAD).all() and (cap[first]==0).all() and (cap>=0).all() and (cap<=1+TOL).all()
    for mi,v in enumerate(MODELS):
        base=data["baseline"][mi].astype(float)
        full=data["full_lag"][mi].astype(float)
        prior=read(ARCHIVE/"lag"/f"{v}{seed}"/"complete.json")["records"]
        for condition,values in (("original",base),("one_step_lag",full)):
            record,=[r for r in prior if r["condition"]==condition]
            assert abs(avg(values)-record["val_nll"])<1e-5
        for d in DOSES:
            tag=f"{mi}_{int(d*100)}"
            nll,ctx,relative=[data[tag+"_"+k] for k in ("loss","ctx","relative")]
            assert nll.shape==ctx.shape==relative.shape==(6,len(y))
            assert all(np.isfinite(t).all() for t in (nll,ctx,relative))
            assert np.max(np.abs(nll[:,first]-base[first]))<1e-5 and np.max(ctx[:,first])<1e-5
            for sample,mask in (("all",use),("exact",use&(cap>=d)),
                                ("common50",use&(cap>=.50)),("no_eos",use&(y!=EOS))):
                assert mask.any()
                tagvals=dict(sample=sample,variant=v,seed=seed,dose=d,steps=int(mask.sum()),
                             coverage=avg(cap[mask]>=d),tv=avg(np.minimum(d,cap[mask])),
                             positive_tv=avg(cap[mask]>1e-8),baseline=avg(base[mask]),
                             full_lag_delta=avg(full[mask]-base[mask]))
                for j,arm in enumerate(ARMS):
                    yield dict(**tagvals,arm=arm,delta_nll=avg(nll[j,mask]-base[mask]),
                               nll=avg(nll[j,mask]),context_l2=avg(ctx[j,mask]),
                               relative_l2=avg(relative[j,mask]))


def greedy_rows(seed,metrics,path):
    assert len(metrics)==(1+len(DOSES)*len(ARMS))*len(MODELS)
    counts=defaultdict(int)
    native={}
    with gzip.open(path,'rt',encoding='utf8') as f:
        for line in f:
            row=json.loads(line)
            key=row["variant"],row["dose"],row["arm"]
            counts[key]+=1
            assert row["seed"]==seed and row["line"]==counts[key]
    assert len(counts)==len(metrics) and set(counts.values())=={1014}
    for r in metrics:
        if r["arm"]=="native":
            native[r["variant"]]=r["bleu4"]
    for row in metrics:
        assert row["seed"]==seed and 0<=row["tv"]<=row["dose"]+TOL
        assert (row["variant"],row["dose"],row["arm"]) in counts
        yield dict(**row,sample="greedy",bleu_loss=native[row["variant"]]-row["bleu4"])


def csv_rows(file):
    with file.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def main():
    design=read(OUT/"design.json")
    assert not design["test_used"] and tuple(design["seeds"])==tuple(SEEDS)
    assert design["code"]==digest(Path(__file__).with_name("closing_perturb.py"))
    trows,grows,errs=[],[],[]
    for seed in SEEDS:
        folder=OUT/f"s{seed}"
        done=read(folder/"complete.json")
        assert done["seed"]==seed and done["design"]==digest(OUT/"design.json")
        assert all(digest(folder/k)==h for k,h in done["files"].items())
        errs.append(done["errors"])
        with np.load(folder/"tokens.npz",allow_pickle=False) as data:
            if seed==SEEDS[0]:
                labels=data["label"]
            assert np.array_equal(data["label"],labels)
            trows.extend(teacher_rows(seed,data))
        grows.extend(greedy_rows(seed,read(folder/"metrics.json"),folder/"greedy.jsonl.gz"))
    assert np.max(errs)<TOL
    teacher=collapse(trows)
    greedy=collapse(grows)
    results=effects(teacher,greedy)
    files={"teacher_seed":teacher,"greedy_seed":greedy,"teacher":reduce_seeds(teacher),
           "greedy":reduce_seeds(greedy),"effects":results}
    for name,rows in files.items():
        save_csv(OUT/(name+".csv"),rows)
    audit=dict(seeds=list(SEEDS),test_used=False,greedy_sentences=1014*len(grows),
               teacher_steps_per_seed=int(len(labels)-1014),greedy_replay_mismatches=sum(r["replay_mismatches"] for r in grows),
               max_errors=dict(zip(("row_sum","negative","pad","tv"),np.max(errs,axis=0).tolist())),
               primary=[r for r in results if r["primary"]],design=digest(OUT/"design.json"),
               summary_code=digest(Path(__file__)),
               outputs={k+".csv":digest(OUT/(k+".csv")) for k in files})
    dump(OUT/"audit.json",audit)
    print(json.dumps({k:audit[k] for k in ("max_errors","greedy_replay_mismatches","primary")},indent=2))


if __name__=="__main__":
    main()
