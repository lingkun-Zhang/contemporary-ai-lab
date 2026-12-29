"""Offline verification and aggregation for free prefix restoration."""
from collections import defaultdict
from statistics import fmean,stdev
from pathlib import Path
import numpy as np

from .closing_restore import OUT,BASE,cp,SEEDS,MODELS,CELLS,read,dump,digest,csvrows,lexical
from .final8 import save_csv
from .closing_summary import grouped,holm,sign_p


def avg(a):
    return float(np.mean(a,dtype=np.float64))


def detail(data):
    prev=data["prior"][:,:,[0,0,1,1,1]]
    stop=data["word_end"][:,:,[0,0,1,1,1]]
    stop_p=data["end_prob"][:,:,[0,0,1,1,1]]
    copy=data["top"]==prev
    return dict(prob=data["prob"],top=copy,word=copy&stop,word_prob=data["prob"]*stop_p)


def matrix_rows(v,seed,d,joint):
    val=detail(d)
    matched=d["feasible"]
    assert matched.any() and (d["both"]|~matched).all()
    assert not matched[:,0].any() and not matched[:,-1].any()
    assert (d["logged"][matched]+1e-6>=d["shared"][matched]).all()
    for subset,mask in (("paired",matched),("same",matched&d["identical"]),
                        ("different",matched&~d["identical"]),("joint",joint),
                        ("unclipped",matched&(d["logged"]-d["shared"]<1.e-7))):
        assert mask.any()
        for i,cell in enumerate(CELLS):
            count=int(mask.sum())
            metrics={k:avg(x[:,:,i][mask]) for k,x in val.items()}
            tm=d["logged"] if i==4 else d["shared"]
            n=int(val["word"][:,:,i][mask].sum())
            yield dict(variant=v,seed=seed,subset=subset,cell=cell,n=count,repeat_n=n,
                       tv=avg(tm[mask]) if i in (1,3,4) else 0.,**metrics)


def summary_matrix(rows):
    means=[]
    for key,batch in grouped(rows,("variant","subset","cell")).items():
        assert len(batch)==8 and {r["seed"] for r in batch}==set(SEEDS)
        item=dict(variant=key[0],subset=key[1],cell=key[2],n=sum(r["n"] for r in batch),
                  repeat_n=sum(r["repeat_n"] for r in batch))
        for k in ("tv","prob","word_prob","top","word"):
            x=[r[k] for r in batch]
            item[k]=fmean(x)
            item[k+"_sd"]=stdev(x)
        means.append(item)
    return means


def effects(rows):
    idx={(r["variant"],r["seed"],r["cell"],r["subset"]):r for r in rows}
    out=[]
    tests=[]
    for subset in ("paired","same","different","unclipped","joint"):
        for v in MODELS:
            for metric in ("prob","word_prob","top","word"):
                def diff(x,y):
                    return [100*(idx[v,s,x,subset][metric]-idx[v,s,y,subset][metric]) for s in SEEDS]
                for name,x in (("ND-NN",diff("ND","NN")),("DD-DN",diff("DD","DN")),
                               ("DN-NN",diff("DN","NN")),("DD-ND",diff("DD","ND")),
                               ("DD-NN",diff("DD","NN")),
                               ("interaction",[a-b for a,b in zip(diff("DD","DN"),diff("ND","NN"))])):
                    primary=metric=="word" and subset=="paired" and v=="S" and name in ("ND-NN","DD-DN")
                    row=dict(variant=v,subset=subset,metric=metric,contrast=name,mean_pp=fmean(x),
                             sd_pp=stdev(x),pos=sum(z>1e-12 for z in x),neg=sum(z< -1.e-12 for z in x),
                             primary=primary,p_sign=sign_p(x) if primary else "",p_holm="",
                             **{f"s{s}":z for s,z in zip(SEEDS,x)})
                    if primary:
                        tests.append(row)
                    if subset=="same" and name in ("DN-NN","DD-ND") and metric in ("word","top"):
                        assert max(map(abs,x))==0
                    out.append(row)
    assert len(tests)==2
    holm(tests)
    return out,tests


def indicators(r):
    # If a chosen continuation extends the preceding BPE, it is counted separately.
    same=r["same_slot"] and r["intact"]
    strict=(not same) and r["intact"] and bool(r["next_word"])
    return dict(changed=int(r["changed"]),removed=int(not same),retained=int(same),
                replacement=int(strict),extended=int(not r["intact"]),
                no_next=int(r["intact"] and not r["next_word"]),immediate_eos=int(r["next_eos"]),
                truncated=int(not r["ended"]),clean_end=int(not r["remaining"]),
                clean_strict=int(strict and not r["remaining"] and r["ended"]),
                other_repeat=int(not same and r["remaining"]),shared_prefix=int(r["identical"]),
                other_live=int(r["native_live"]))


def rec_summary(rows):
    result=[]
    for v in MODELS:
        all_rows=[r for r in rows if r["variant"]==v]
        new=[r for r in all_rows if r["new"]]
        for cohort,batch in (("all",all_rows),("new",new),
                             ("same",[r for r in new if r["identical"]]),
                             ("different",[r for r in new if not r["identical"]])):
            for seed in (*SEEDS,"pooled"):
                items=[r for r in batch if seed=="pooled" or r["seed"]==seed]
                if not items:
                    continue
                vals=[indicators(r) for r in items]
                counts={k:sum(z[k] for z in vals) for k in vals[0]}
                assert counts["replacement"]+counts["extended"]+counts["no_next"]==counts["removed"]
                assert counts["other_repeat"]+counts["clean_end"]==counts["removed"]
                assert counts["changed"]>=counts["removed"]
                n=len(items)
                result.append(dict(variant=v,cohort=cohort,seed=seed,n=n,unique_lines=len({r["line"] for r in items}),
                                   **counts,**{k+"_rate":t/n for k,t in counts.items()}))
    return result


def context_counts(data,seed,v,induced):
    both=data["both"]
    eligible=both&data["clean"]
    changed=eligible&(data["ids"][:,:,0]!=data["top"][:,:,1])
    idx=[(r["line"]-1,r["step"]-1) for r in induced if r["variant"]==v and r["seed"]==seed]
    assert len(set(idx))==len(idx) and all(changed[a,b] for a,b in idx)
    active=data["active"].copy()
    active[:,0,:]=False
    cap=data["logged"]-data["shared"]>1.e-7
    return dict(variant=v,seed=seed,native_steps=int(active[:,:,0].sum()),lag_steps=int(active[:,:,1].sum()),
                both=int(both.sum()),same=int(data["identical"].sum()),clipped=int((cap&both).sum()),
                paired=int(data["feasible"].sum()),paired_clipped=int((cap&data["feasible"]).sum()),
                clean_sentences=int(eligible.any(1).sum()),eligible_steps=int(eligible.sum()),
                changed_steps=int(changed.sum()),induced=len(idx),affected=len(set(k for k,t in idx)),
                same_induced=sum(int(data["identical"][a,b]) for a,b in idx))


def main():
    plan=read(OUT/"design.json")
    assert plan["script"]==digest(Path(__file__).with_name("closing_restore.py"))
    assert plan["previous_events"]==digest(BASE/"new_lag_repetitions.csv")
    assert list(SEEDS)==plan["seeds"] and not plan["test_used"]
    records=[]
    recovered=[]
    induced=[]
    logged=[]
    states=[]
    for s in SEEDS:
        out=OUT/f"s{s}"
        marker=read(out/"complete.json")
        assert marker["plan"]==digest(OUT/"design.json") and marker["seed"]==s
        assert all(digest(out/k)==h for k,h in marker["files"].items())
        states.append(marker)
        recovered.extend(read(out/"recovery.json"))
        induced.extend(read(out/"induction.json"))
        data={}
        for v in MODELS:
            with np.load(out/f"{v}.npz",allow_pickle=False) as f:
                data[v]={k:f[k] for k in f.files}
        joint=data["B"]["feasible"]&data["S"]["feasible"]
        for v in MODELS:
            records.extend(matrix_rows(v,s,data[v],joint))
            logged.append(context_counts(data[v],s,v,induced))
    reference=csvrows(BASE/"repetition_seed.csv")
    for r in reference:
        if r["arm"]=="lag":
            group=[a for a in recovered if a["variant"]==r["variant"] and a["seed"]==int(r["seed"])]
            assert len(group)==int(r["after"]) and sum(a["new"] for a in group)==int(r["new"])
    totals=[]
    for (v,),group in grouped(logged,("variant",)).items():
        totals.append(dict(variant=v,seed="pooled",**{k:sum(r[k] for r in group) for k in group[0]
                                                    if k not in ("seed","variant")}))
    matrix=summary_matrix(records)
    contrasts,tests=effects(records)
    by_seed=rec_summary(recovered)
    tables=dict(matrix_seed=records,matrix=matrix,effects=contrasts,coverage=logged+totals,
                recovery=by_seed,recovery_cases=[dict(**r,**{k:z for k,z in indicators(r).items()
                                                if k not in r}) for r in recovered],induction_cases=induced)
    for name,items in tables.items():
        save_csv(OUT/(name+".csv"),items)
    audit=dict(seeds=plan["seeds"],test_used=False,design=digest(OUT/"design.json"),
               code=digest(Path(__file__)),replayed=sum(r["checked"] for r in states),
               max_attention_errors=np.max([r["errors"] for r in states],axis=0).tolist(),
               tests=tests,legends="Rates are fractions. Paired matrix and effects average seeds equally. "
               "Pooled recovery and coverage total seed-sentence or seed-step counts. N=native, D=lag. "
               "Row letter=generated history, column letter=current read. The four cells use shared TV. "
               "Observed_DD retains factual dose. Paired subset requires single alphabetic word-start "
               "pieces immediately before the step on both prefixes, excludes first step and final cap. "
               "Word requires top-1 copy and neutral following boundary/EOS. Full event cases use regex "
               "word detection over the entire actual-policy suffix. Replacement requires a different "
               "next word and unchanged previous word. Clean_strict also requires no other repeats and EOS.",
               files={k:digest(OUT/(k+".csv")) for k in tables})
    dump(OUT/"audit.json",audit)
    print("Replayed",audit["replayed"])
    for item in by_seed:
        if item["seed"]=="pooled" and item["cohort"]=="new":
            print({k:v for k,v in item.items() if not k.endswith("_rate")})
    print(totals)
    print(tests)


if __name__=="__main__":
    main()
