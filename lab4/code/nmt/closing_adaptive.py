"""Locked, reference-free decoding on original Multi30K validation and test sets."""
from pathlib import Path
import time
import torch

from . import adaptive_decode as ad
from .data import ROOT,tokenizer,bpe_hash,load_pairs,batch_ids,collate
from .final8 import (SEEDS,DECODE,SPLITS,OUT as OLD,load,rows_at,check_output,
                     read,dump,digest)
from .inference import save_rows
from .attention_lag import adjacent_word

OUT=ROOT/"results/closing/adaptive"
VARIANTS=("B","S")
BATCH=64
CAP=64


def freeze():
    prior=read(OLD/"design.json")
    assert digest(OLD/"design.json")==read(OLD/"started.json")["design_sha"]
    assert prior["tokenizer"]==bpe_hash() and prior["seeds"]==list(SEEDS)
    assert prior["decode"]=={k:list(v) for k,v in DECODE.items()}
    assert all(prior["split_hashes"][k]==digest(ROOT/f"data/multi30k/{k}.jsonl") for k in SPLITS)
    assert all(digest(ROOT/"nmt"/(k+".py"))==h for k,h in prior["files"].items())
    design=dict(seeds=list(SEEDS),variants=list(VARIANTS),splits=list(SPLITS),
                decoders=list(DECODE),methods=list(ad.METHODS),max_len=CAP,batch=BATCH,
                decode=prior["decode"],tokenizer=bpe_hash(),prior=digest(OLD/"design.json"),
                input_hashes={k:prior["split_hashes"][k] for k in SPLITS},
                source=digest(Path(__file__)),policy=digest(Path(ad.__file__)),
                models={v+str(s):prior["models"][v+str(s)]["weights"] for v in VARIANTS for s in SEEDS},
                proposal="No artificial lag, training, reference lookup, hidden labels, validation sweep "
                         "or test tuning. Reproduce native output exactly. Only trigger on a complete "
                         "adjacent repeated word, ignoring case and punctuation. Consider native, "
                         "collapsed candidate, one same-width re-decode with the first repeated word's "
                         "initial piece blocked at its exact original prefix, and its collapse if needed. "
                         "Empty or unfinished retries excluded. The decoder never sees references.",
                method="dedup directly removes second copies. hard picks the highest likelihood clean "
                       "candidate. fixed subtracts log(4) per adjacent duplicate. adaptive subtracts "
                       "log(16)*overlap per duplicate. Overlap is the sum of elementwise minima over "
                       "real source pieces, excluding BOS/EOS/PAD, averaging target piece attention by "
                       "word. Rank candidates with frozen unmasked model likelihood plus penalty, then "
                       "length normalization exponent 0.6, on both first-pass decoders. For identical "
                       "score, keep earlier candidate (native first).",
                alpha=ad.ALPHA,fixed=ad.FIXED,maximum=ad.MAX_PENALTY,
                primary="Two comparisons: corpus BLEU-4 of adaptive minus native, S on the archived "
                        "test split for greedy and beam4. Equal seed weights. Two-sided paired exact "
                        "sign tests with Holm for two. 3000 crossed sentence and seed bootstraps with "
                        "seed 20261220. All other estimates descriptive. Previous baseline results "
                        "on this test set were known; supplementary evaluation only. Score all systems "
                        "on the full set including unchanged and empty translations.",
                prior_results_known=True,test_used=True)
    dest=OUT/"design.json"
    if dest.exists():
        assert read(dest)==design
    else:
        dump(dest,design)
    return digest(dest)


def record(pair,result):
    return dict(line=pair.line,de=pair.de,reference=pair.en,hypothesis=result.text,
                ended=result.ended,tokens=len(result.ids),source_words=len(pair.de.split()))


def check_cache(mark,plan):
    if not mark.is_file():
        return False
    meta=read(mark)
    assert meta["plan"]==plan and set(meta["hashes"])==set(ad.METHODS)
    assert all(digest(mark.parent/k/"predictions.jsonl")==h for k,h in meta["hashes"].items())
    assert digest(mark.parent/"traces.json")==meta["traces"]
    return True


@torch.inference_mode()
def run_one(split,v,s,decoder,net,meta,sp,pairs,plan):
    run=v+str(s)
    dest=OUT/split/run/decoder
    mark=dest/"complete.json"
    if check_cache(mark,plan):
        return
    base=OLD/split/run/decoder
    ref=read(base/"metrics.json")
    assert digest(base/"predictions.jsonl")==ref["sha256"] and ref["weights"]==meta["weights"]
    beam,alpha=DECODE[decoder]
    assert ref["count"]==len(pairs) and (beam,alpha)==(ref["beam"],ref["alpha"])
    gpu=torch.device("cuda")
    baseline=[]
    torch.cuda.synchronize()
    start=time.perf_counter()
    for ids in batch_ids(pairs,BATCH):
        src,_,_=collate(pairs,ids,gpu)
        seq=ad.generate(net,src,beam=beam,alpha=alpha,max_len=CAP)
        baseline.extend(ad.unpack(tokens,sp) for tokens in seq.tolist())
    torch.cuda.synchronize()
    native_seconds=time.perf_counter()-start
    assert len(baseline)==len(pairs)
    native=[record(p,o) for p,o in zip(pairs,baseline,strict=True)]
    old=rows_at(base)
    assert native==old,(split,run,decoder,sum(a!=b for a,b in zip(native,old)))
    start=time.perf_counter()
    hits=[j for j,r in enumerate(baseline) if ad.repeated(r.text)]
    assert hits==[j for j,r in enumerate(baseline) if adjacent_word(r.text)]
    results={k:native.copy() for k in ad.METHODS}
    traces=[]
    for lo in range(0,len(hits),BATCH):
        ids=hits[lo:lo+BATCH]
        src,_,_=collate(pairs,ids,gpu)
        choices=ad.revise(net,src,[baseline[j] for j in ids],sp,beam,alpha,CAP)
        for j,(out,detail) in zip(ids,choices,strict=True):
            assert out["native"]==baseline[j]
            traces.append(dict(line=pairs[j].line,**detail))
            for k in ad.METHODS:
                results[k][j]=record(pairs[j],out[k])
    torch.cuda.synchronize()
    extra_seconds=time.perf_counter()-start
    assert results["native"]==old
    for k,rows in results.items():
        check_output(rows,pairs)
        assert all(a==b for i,(a,b) in enumerate(zip(rows,old)) if i not in hits)
        if k in ("dedup","hard"):
            assert all(not adjacent_word(r["hypothesis"]) for r in rows)
        save_rows(dest/k,rows)
    dump(dest/"traces.json",traces)
    dump(mark,dict(plan=plan,run=run,variant=v,seed=s,decoder=decoder,split=split,
                   weights=meta["weights"],baseline=ref["sha256"],n=len(pairs),hits=len(hits),
                   seconds_native=native_seconds,seconds_revision=extra_seconds,
                   traces=digest(dest/"traces.json"),
                   hashes={k:digest(dest/k/"predictions.jsonl") for k in results}))


def main():
    torch.set_num_threads(2)
    plan=freeze()
    sp=tokenizer()
    data={split:load_pairs(sp,split) for split in SPLITS}
    for s in SEEDS:
        for v in VARIANTS:
            net=None
            for split in SPLITS:
                for decoder in DECODE:
                    req=OUT.parent/"pause.request"
                    if req.exists():
                        req.replace(OUT.parent/"pause.done")
                        raise SystemExit(75)
                    if check_cache(OUT/split/(v+str(s))/decoder/"complete.json",plan):
                        continue
                    if net is None:
                        net,meta=load(v,s,torch.device("cuda"))
                    run_one(split,v,s,decoder,net,meta,sp,data[split],plan)
            del net
        print(time.strftime("%H:%M:%S"),s,"verified",flush=True)


if __name__=="__main__":
    main()
