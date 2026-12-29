"""Offline audit of adaptive edits and the real incremental effects of the attention gate."""
import csv
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean

OUT=Path(__file__).resolve().parents[1]/"results/closing/adaptive"


def read(file):
    return json.loads(file.read_text(encoding="utf8"))


def digest(file):
    with file.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def table(name):
    with (OUT/(name+".csv")).open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def save(name,items):
    with (OUT/(name+".csv")).open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(items[0]))
        w.writeheader()
        w.writerows(items)


def model_pick(trace,config):
    scores={}
    for k,item in trace["options"].items():
        n=len(item["overlaps"])
        scale=((5+item["steps"])/6)**config["alpha"]
        penalties=dict(lm=0,fixed=config["fixed"]*n,adaptive=config["maximum"]*sum(item["overlaps"]))
        scores[k]={name:(item["raw"]-p)/scale for name,p in penalties.items()}
        assert all(math.isclose(scores[k][m],item[m],abs_tol=1e-9) for m in penalties)
    for m in ("adaptive","fixed","hard"):
        keys=[k for k in scores if m!="hard" or not trace["options"][k]["overlaps"]]
        proposed=max(keys,key=lambda k:scores[k]["lm" if m=="hard" else m])
        assert proposed==trace["chosen"][m]


def main():
    plan=read(OUT/"design.json")
    audit=read(OUT/"audit.json")
    assert digest(OUT/"design.json")==audit["plan"]
    assert all(digest(OUT/k)==h for k,h in audit["hashes"].items())
    summaries={(r["split"],r["variant"],r["decoder"],r["method"]):r for r in table("summary")}
    rec=[]
    compare=[]
    for split in plan["splits"]:
        for v in plan["variants"]:
            for d in plan["decoders"]:
                info=dict(split=split,variant=v,decoder=d)
                group=[]
                times=[]
                for seed in plan["seeds"]:
                    path=OUT/split/(v+str(seed))/d
                    done=read(path/"complete.json")
                    assert done["plan"]==audit["plan"] and digest(path/"traces.json")==done["traces"]
                    texts={}
                    scores={}
                    for m in plan["methods"]:
                        assert digest(path/m/"predictions.jsonl")==done["hashes"][m]
                        assert digest(path/m/"f1.json")==audit["per_row_f1"][(path/m/"f1.json").relative_to(OUT).as_posix()]
                        texts[m]=[json.loads(x)["hypothesis"] for x in (path/m/"predictions.jsonl").read_text(encoding="utf8").splitlines()]
                        scores[m]=read(path/m/"f1.json")
                    times.append((done["seconds_native"],done["seconds_revision"]))
                    for trace in read(path/"traces.json"):
                        model_pick(trace,plan)
                        i=trace["line"]-1
                        assert all(trace["options"][trace["chosen"][m]]["text"]==texts[m][i] for m in plan["methods"])
                        overlap=trace["options"]["native"]["overlaps"]
                        row=dict(**info,seed=seed,line=i+1,duplicates=len(overlap),overlap=fmean(overlap),
                                 pick=trace["chosen"]["adaptive"],native=texts["native"][i],adaptive=texts["adaptive"][i],
                                 fixed=texts["fixed"][i],hard=texts["hard"][i],dedup=texts["dedup"][i])
                        for other in ["native","fixed","hard","dedup"]:
                            row["differs_"+other]=int(row["adaptive"]!=row[other])
                            row["f1_vs_"+other]=scores["adaptive"][i]-scores[other][i]
                        rec.append(row)
                        group.append(row)
                n=len(group)
                assert n==int(summaries[split,v,d,"native"]["adjacent_total"])
                assert sum(x["differs_native"] for x in group)==int(summaries[split,v,d,"adaptive"]["changed_total"])
                picks=Counter(x["pick"] for x in group)
                row=dict(**info,triggers=n,distinct_lines=len({x["line"] for x in group}),
                         native_seconds=sum(t[0] for t in times),extra_seconds=sum(t[1] for t in times),
                         **{"choose_"+p:picks[p] for p in ("native","dedup","retry","retry_dedup")})
                for other in ["native","fixed","hard","dedup"]:
                    vals=[x["f1_vs_"+other] for x in group if x["differs_"+other]]
                    row["different_"+other]=len(vals)
                    row["better_"+other]=sum(x>1e-6 for x in vals)
                    row["worse_"+other]=sum(x< -1e-6 for x in vals)
                    row["avg_f1_changed_vs_"+other]=fmean(vals) if vals else 0.
                    for a in ("higher","lower"):
                        choose=[x["overlap"] for x in group if x["differs_"+other] and
                                ((a=="higher")==bool(x["f1_vs_"+other]>0))]
                        row[a+"_overlap_"+other]=fmean(choose) if choose else ""
                compare.append(row)
    assert sum(x["triggers"] for x in compare)==len(rec)
    save("actions",rec)
    save("comparison",compare)
    print("Verified",len(rec),"triggered candidate sets on all splits.")


if __name__=="__main__":
    main()
