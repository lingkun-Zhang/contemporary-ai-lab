"""Collect validation adjacent-repetition counts, no model inference."""
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path
import hashlib
import csv

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"results/closing/perturb"
MODELS=("B","S")
BASE=OUT.parent


def digest(filename):
    with filename.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def csv_rows(filename):
    with filename.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def repeats():
    from .closing_summary import collapse
    from .closing_perturb import ARMS,SEEDS,adjacent_word
    from .final8 import save_csv,read
    source=ROOT/"data/multi30k/val.jsonl"
    assert digest(source)==read(OUT/"design.json")["val"]
    pairs=[json.loads(x) for x in source.read_text(encoding="utf8").splitlines()]
    gold={i for i,r in enumerate(pairs,1) if adjacent_word(r["en"])}
    rows=[]
    examples=[]
    for seed in SEEDS:
        groups=defaultdict(dict)
        f=OUT/f"s{seed}"/"greedy.jsonl.gz"
        assert digest(f)==read(f.parent/"complete.json")["files"][f.name]
        with gzip.open(f,"rt",encoding="utf8") as lines:
            for line in lines:
                r=json.loads(line)
                if r["dose"] in (0,.25):
                    groups[r["variant"],r["arm"]][r["line"]]=r["hypothesis"]
        for v in MODELS:
            repeated={a:{i for i,h in groups[v,a].items() if adjacent_word(h)} for a in ("native",*ARMS)}
            skip=repeated["native"]|gold
            for arm in ARMS:
                assert len(groups[v,arm])==len(pairs)
                new=repeated[arm]-skip
                rows.append(dict(sample="greedy",variant=v,arm=arm,seed=seed,dose=.25,
                                 native=len(repeated["native"]),after=len(repeated[arm]),
                                 eligible=len(pairs)-len(skip),new=len(new)))
                if arm=="lag":
                    for i in sorted(new):
                        examples.append(dict(variant=v,seed=seed,line=i,**pairs[i-1],
                                             native=groups[v,"native"][i],lag=groups[v,"lag"][i]))
    score=collapse(rows)
    save_csv(BASE/"repetition_seed.csv",score)
    save_csv(BASE/"new_lag_repetitions.csv",examples)
    counts=Counter(r['line'] for r in examples if r['variant']=="S")
    line=min(counts,key=lambda x:(-counts[x],x),default=None)
    print("Most frequent new adjacent repetition in S",line,counts[line])
    for v in MODELS:
        for arm in ("lag","left","right","spatial","random"):
            t=[r for r in score if r["variant"]==v and r["arm"]==arm]
            print(v,arm,*(sum(r[k] for r in t) for k in ("native","after","new","eligible")))
    return line,counts[line]



if __name__=="__main__":
    repeats()
    audit=dict(source=digest(Path(__file__)),
               input=digest(OUT/"audit.json"),
               output={n:digest(BASE/n) for n in ("new_lag_repetitions.csv","repetition_seed.csv")})
    (BASE/"events_audit.json").write_text(json.dumps(audit,indent=2),encoding="utf8")
