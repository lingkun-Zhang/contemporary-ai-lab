"""Paired analysis after all immediate repetition runs have finished."""
from pathlib import Path
from statistics import fmean,stdev
from collections import defaultdict
import numpy as np
from .closing_immediate import OUT,cp,MODES,KEYS,ARMS,TESTS,read,dump,digest,save_csv
from .closing_summary import GROUPS,csv_rows,grouped,sign_p,holm

BASE=("repeat","correct","margin","conditional","folded","word","top1","word_top1","top_correct")
METRICS=BASE+("switch","switch_all","correct_switch","word_switch","sentence_prob","full_tv_prob")
FIELDS=("variant","mode","arm")
NATIVE="native"


def mean(v):
    return float(np.mean(v,dtype=np.float64))


def summarize_item(prev,gold,prob,correct,conditional,folded,stop,top,stop_top):
    repeat=top==prev
    return dict(repeat=prob,correct=correct,margin=correct-prob,conditional=conditional,folded=folded,
                word=prob*stop,top1=repeat,word_top1=repeat & stop_top,top_correct=top==gold)


def scalars(data,baseline,line_weights,eligible):
    base_non=~baseline["top1"]
    new=data["top1"] & base_non
    word_non=~baseline["word_top1"]
    safe=baseline["top_correct"]
    out={k:mean(data[k]) for k in BASE}
    out.update(switch=mean(data["top1"][base_non]),switch_all=mean(new),
               correct_switch=mean(data["top1"][safe]),word_switch=mean(data["word_top1"][word_non]),
               sentence_prob=float(np.sum(data["repeat"]*line_weights)),full_tv_prob=mean(data["repeat"][eligible]),
               opportunities=int(base_non.sum()),switch_n=int(new.sum()),top1_n=int(data["top1"].sum()),
               top1_lost=int((~data["top1"] & ~base_non).sum()),word_switch_n=int((data["word_top1"] & word_non).sum()),
               safe_n=int(safe.sum()),correct_switch_n=int(data["top1"][safe].sum()))
    return out


def per_seed(seed,r,weights,ex):
    n=len(weights)
    prev,gold=r["prev"],r["gold"]
    for i,v in enumerate(cp.MODELS):
        stop=r["stop_prob"][i].astype(float)
        stop_top=r["stop_top"][i]
        a={k:r[k][i].astype(float) for k in ["repeat","correct","conditional","folded"]}
        top=r["top"][i]
        def fetch(j):
            return summarize_item(prev,gold,a["repeat"][j],a["correct"][j],a["conditional"][j],
                                  a["folded"][j],stop,top[j],stop_top)
        native=fetch(0)
        for j,mode in enumerate(MODES):
            requested=int(mode[2:])/100 if mode.startswith("tv") else .25
            full=r["cap"]>=requested
            ref=scalars(native,native,weights,full)
            arms={}
            for k,arm in enumerate(("native",*ARMS)):
                col=0 if k==0 else len(ARMS)*j+k
                assert KEYS[col]==("native" if not k else mode+"_"+arm)
                data=fetch(col)
                s=scalars(data,native,weights,full)
                assert s["top1_n"]==ref["top1_n"]+s["switch_n"]-s["top1_lost"]
                tv=mean(r["tv"][j,i,k-1]) if k else 0.
                size=mean(r["size"][j,i,k-1]) if k else 0.
                arms[arm]=dict(n=n,coverage=mean(full),tv=tv,matched_size=size,**s,
                               **{f"d_{metric}_pp":100*(s[metric]-ref[metric]) for metric in METRICS})
                if mode=="tv25":
                    ex[v,arm].append((data["repeat"],data["correct"],data["top1"],data["word_top1"],data["top_correct"]))
            for ctrl,names in GROUPS.items():
                arms[ctrl]={k:fmean(arms[m][k] for m in names) for k in arms["native"]}
            for arm,x in arms.items():
                assert all(np.isfinite(z) for z in x.values())
                yield dict(seed=seed,variant=v,mode=mode,arm=arm,**x)


def average_rows(rows):
    for key,items in grouped(rows,FIELDS).items():
        assert len(items)==8 and {r["seed"] for r in items}==set(cp.SEEDS)
        means={}
        for name in items[0]:
            if name in FIELDS or name=="seed":
                continue
            xs=[float(x[name]) for x in items]
            means[name]=fmean(xs)
            if name in METRICS or name.startswith("d_"):
                means[name+"_sd"]=stdev(xs)
            if name.endswith("_n") or name in ("opportunities","top1_lost"):
                means[name+"_total"]=sum(xs)
        yield dict(zip(FIELDS,key),seeds=8,**means)


def contrasts(rows):
    out,main=[],[]
    idx={(r["variant"],r["seed"],r["mode"],r["arm"]):r for r in rows}
    for mode in MODES:
        for metric in METRICS:
            def get(v,s,a):
                return idx[v,s,mode,a][metric]
            for against in ("native","left","right","spatial","random"):
                values={v:[100*(get(v,s,"lag")-get(v,s,against)) for s in cp.SEEDS] for v in cp.MODELS}
                values["S-B"]=[a-b for a,b in zip(values["S"],values["B"])]
                for who,x in values.items():
                    primary=(mode=="tv25" and metric=="repeat" and (who,against) in TESTS)
                    row=dict(mode=mode,metric=metric,which=who,against=against,
                             mean_pp=fmean(x),sd_pp=stdev(x),min_pp=min(x),max_pp=max(x),
                             pos=sum(z>1e-12 for z in x),neg=sum(z < -1e-12 for z in x),
                             primary=primary,p_sign=sign_p(x) if primary else "",p_holm="",
                             **{f"s{s}":z for s,z in zip(cp.SEEDS,x)})
                    out.append(row)
                    if primary:
                        main.append(row)
    assert len(main)==len(TESTS)
    holm(main)
    return out,main


def by_position(ex,positions):
    means={}
    for (v,arm),seq in ex.items():
        assert len(seq)==len(cp.SEEDS)
        entries=[np.stack(x) for x in zip(*seq,strict=True)]
        means[v,arm]=entries
    out=[]
    for i,pos in enumerate(positions):
        for v in cp.MODELS:
            nat=means[v,"native"]
            lg=means[v,"lag"]
            def val(a,j=0):
                return mean(means[v,a][j][:,i])
            switch=(~nat[2][:,i])&lg[2][:,i]
            gold_to_repeat=nat[4][:,i]&lg[2][:,i]
            out.append(dict(variant=v,**pos,p_native=val("native"),p_lag=val("lag"),
                            p_left=val("left"),p_right=val("right"),
                            p_random=fmean(val(a) for a in GROUPS["random"]),
                            gold_native=val("native",1),gold_lag=val("lag",1),
                            new_top=int(switch.sum()),gold_to_repeat=int(gold_to_repeat.sum()),
                            gold_to_word=int((gold_to_repeat&lg[3][:,i]).sum()),
                            new_word=int(((~nat[3][:,i])&lg[3][:,i]).sum())))
    return sorted(out,key=lambda r:(r["variant"],-r["gold_to_word"],-r["gold_to_repeat"],
                                    -r["new_top"],int(r["line"]),int(r["step"])))


def main():
    path=OUT/"design.json"
    design=read(path)
    assert design["seeds"]==list(cp.SEEDS) and not design["test_used"]
    assert digest(Path(__file__).with_name("closing_immediate.py"))==design["script"]
    assert digest(OUT/"positions.csv")==design["positions"]
    positions=csv_rows(OUT/"positions.csv")
    assert len(positions)==design["n"]
    lines=np.array([int(r["line"]) for r in positions])
    weights=1/(np.bincount(lines)[lines]*len(np.unique(lines)))
    assert abs(sum(weights)-1.)<1.e-9
    rows,ex,done=[],defaultdict(list),[]
    for seed in cp.SEEDS:
        f=OUT/f"s{seed}.npz"
        state=read(f.with_suffix(".json"))
        assert state["plan"]==digest(path) and state["sha"]==digest(f) and state["seed"]==seed
        done.append(state)
        with np.load(f,allow_pickle=False) as cache:
            data={k:cache[k] for k in cache}
            assert data["repeat"].shape==(2,len(KEYS),len(positions))
            assert all(np.array_equal(data[k],[int(r[k]) for r in positions]) for k in ("prev","gold"))
            rows.extend(per_seed(seed,data,weights,ex))
    effects,tests=contrasts(rows)
    outputs=dict(by_seed=rows,summary=list(average_rows(rows)),effects=effects,positions_tv25=by_position(ex,positions))
    for key,values in outputs.items():
        save_csv(OUT/(key+".csv"),values)
    audit=dict(design=digest(path),code=digest(Path(__file__)),seeds=list(cp.SEEDS),test_used=False,
               target_positions=design["n"],sentences=len(np.unique(lines)),checkpoints=len(cp.SEEDS)*2,
               predictions=len(positions)*len(cp.SEEDS)*len(KEYS)*2,
               nll_replay_error_max=max(r["nll_replay_max"] for r in done),
               attention_error_max=np.max([r["errors"] for r in done],axis=0).tolist(),
               primary=tests,outputs={k:digest(OUT/(k+".csv")) for k in outputs},
               units="Fields are proportions unless ending in pp (percentage points), _n (counts), "
                     "or _total (across checkpoints). Averages over control arms precede averages over seeds. "
                     "switch conditional on non-repeat at baseline, switch_all all positions. "
                     "word means exact previous ID followed by another word start or EOS. "
                     "full_tv_prob on eligible TV before context shrinkage. "
                     "top1_lost counts repeat decisions that became non-repeat.")
    dump(OUT/"audit.json",audit)
    for t in tests:
        print(t["which"],"lag minus",t["against"],round(t["mean_pp"],5),t["pos"],t["p_holm"])


if __name__=="__main__":
    main()
