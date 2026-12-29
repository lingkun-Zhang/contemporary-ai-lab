"""Offline five-metric evaluation of frozen validation and supplemental test outputs."""
import gc
from itertools import product
import math
import time

import torch
from tools.evaluate import bert_f1, metrics, MODEL
from .final8 import (OUT, METRICS, SEEDS, OLD, VARIANTS, DECODE, SPLITS, ref_path, save_csv,
                     rows_at, pause, read, dump, digest, check_output, tokenizer, load_pairs)
from .diagnostics import repeated_phrase


def verify_group(dest,meta,rows):
    m=read(dest/"metrics.json")
    assert all(m[k]==value for k,value in meta.items())
    assert m["count"]==len(rows)==SPLITS[m["split"]] and m["backbone"]==MODEL
    assert all(math.isfinite(m[k]) for k in METRICS)
    payload=read(dest/"f1.json")
    assert digest(dest/"f1.json")==m["f1_sha256"] and len(payload)==len(rows)
    assert abs(sum(payload)/len(payload)-m["BERTScore_F1"])<1e-6
    if m["split"]=="test" and m["variant"] in ("B","C") and m["seed"] in OLD:
        ref=read(ref_path(m["variant"],m["seed"],m["decode"])/"metrics.json")
        for k in METRICS:
            assert abs(m[k]-ref[k]) < (1.e-5 if k=="BERTScore_F1" else 1.e-8),(m["run"],k)
    return m


def score_group(split,s,pairs,design):
    packets=[]
    hyps,refs=[],[]
    for v,mode in product(VARIANTS,DECODE):
        run=v+str(s)
        dest=OUT/split/run/mode
        meta=read(dest/"decoded.json")
        rows=rows_at(dest)
        check_output(rows,pairs)
        assert meta["sha256"]==digest(dest/"predictions.jsonl") and meta["weights"]==design["models"][run]["weights"]
        assert [meta[k] for k in ("split","variant","seed","run","decode")]==[split,v,s,run,mode]
        assert (meta["beam"],meta["alpha"])==DECODE[mode]
        assert [r['hypothesis'] for r in rows]==(dest/"predictions.txt").read_text(encoding="utf8").splitlines()
        packets.append((dest,meta,rows))
        hyps.extend(r["hypothesis"] for r in rows)
        refs.extend(r["reference"] for r in rows)
    if not all((d/"metrics.json").exists() for d,_,_ in packets):
        f1=bert_f1(hyps,refs).cpu()
        assert len(f1)==len(hyps) and torch.isfinite(f1).all()
        for i,(dest,meta,rows) in enumerate(packets):
            j=slice(len(rows)*i,len(rows)*(i+1))
            scores=metrics(hyps[j],refs[j],f1[j])
            extra=dict(repeated=sum(bool(repeated_phrase(r["hypothesis"])) for r in rows),
                       truncated=sum(not r["ended"] for r in rows),
                       empty=sum(not r["hypothesis"].strip() for r in rows))
            dump(dest/"f1.json",f1[j].tolist())
            dump(dest/"metrics.json",dict(**meta,**extra,**scores,f1_sha256=digest(dest/"f1.json")))
        del f1
        gc.collect()
        torch.cuda.empty_cache()
    return [verify_group(*args) for args in packets]


def main():
    assert (OUT/"decoded.csv").is_file()
    design=read(OUT/"design.json")
    assert read(OUT/"started.json")["design_sha"]==digest(OUT/"design.json")
    sp=tokenizer()
    torch.set_num_threads(4)
    results=[]
    for split in SPLITS:
        pairs=load_pairs(sp,split)
        for seed in SEEDS:
            pause()
            results.extend(score_group(split,seed,pairs,design))
            print(time.strftime("%H:%M:%S"),split,seed,"scored",flush=True)
    assert len(results)==96 and sum(r['count'] for r in results)==96672
    save_csv(OUT/"scores.csv",results)
    dump(OUT/"scores.json",dict(groups=len(results),scores_sha256=digest(OUT/"scores.csv"),
                                  prediction_count=sum(r['count'] for r in results),
                                  verified_original_test_groups=12))


if __name__=="__main__":
    main()
