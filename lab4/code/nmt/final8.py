"""Locked supplementary evaluation. All 24 models are pre-existing validation winners."""
import csv
from datetime import datetime
import json
from itertools import product

import torch

from .data import ROOT, bpe_hash, tokenizer, load_pairs
from .inference import predict, generation_stats, save_rows
from .core import build
from .readout_model import Readout
from .experiment_io import read, digest, save_csv

OLD = (17, 29, 43)
SEEDS = OLD + (101, 151, 201, 251, 301)
OUT = ROOT / "results/final8"
REF = ROOT / "results/frozen.json"
VARIANTS = ("B","S","C")
DECODE = {"greedy": (1,0.), "beam4": (4,.6)}
SPLITS = {"val":1014,"test":1000}
METRICS = ("BLEU-1","BLEU-2","BLEU-4","ROUGE-L_F1","BERTScore_F1")


def pause():
    req = OUT/"pause.request"
    if req.exists():
        req.replace(OUT/"pause.done")
        raise SystemExit(75)


def dump(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp=path.with_suffix(".pending")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False),encoding="utf8")
    tmp.replace(path)


def folder(v, s):
    if v not in VARIANTS or s not in SEEDS:
        raise ValueError((v, s))
    if v == "S":
        tag = "scale"
    else:
        tag = "alt" if s in OLD else "extra"
    return ROOT / "results" / f"{tag}_s{s}" / v


def load(v, s, device):
    """Check the local training record; never assume a historical checkpoint checksum."""
    directory = folder(v, s)
    name = v + str(s)
    raw = torch.load(directory / "best.pt", weights_only=True, map_location="cpu")
    best = read(directory / "best.json")
    cfg = read(directory / "config.json")
    expected = dict(seed=s, name=v, bpe_hash=bpe_hash(), batch_size=64, max_len=64,
                    train_size=29000, val_size=1014, lr=.0005, smoothing=.1,
                    patience=5, epochs=30, dropout=.1 if v=="C" else .3,
                    betas=[.9, .98 if v=="C" else .999], warmup=1000 if v=="C" else 0)
    assert all(cfg[k] == raw[k] == value for k, value in expected.items())
    assert raw["best_epoch"] == best["epoch"] and raw["val_bleu4"] == best["bleu4"]
    net = build("C", .1) if v == "C" else Readout(v)
    net.load_state_dict(raw["weights"], strict=True)
    net = net.to(device).eval()
    meta = dict(run=name, variant=v, seed=s, weights=digest(directory / "best.pt"),
                parameters=raw["parameters"], best_epoch=best["epoch"],
                bleu4=best["bleu4"], nll=best["val_nll"])
    assert meta["parameters"] == sum(p.numel() for p in net.parameters())
    if v in ("B", "C") and s in OLD:
        plan = read(REF)
        match, = [x for x in plan["checkpoints"] if (x["seed"], x["model"]) == (s, v)]
        assert match["sha256"] == meta["weights"] and match["epoch"] == meta["best_epoch"]
    if (OUT/"design.json").exists():
        assert meta == read(OUT/"design.json")["models"][name]
    return net, meta


def freeze():
    from tools.prepare import verify
    OUT.mkdir(exist_ok=True, parents=True)
    checksum = verify()["data/multi30k/test.jsonl"]["sha256"]
    assert read(REF)["tokenizer_sha256"] == bpe_hash()
    assert (ROOT / "results/test/summary.csv").is_file()
    models={}
    for s in SEEDS:
        batches={}
        for v in VARIANTS:
            net,r=load(v,s,torch.device("cpu"))
            del net
            dest=folder(v,s)
            with (dest/"history.csv").open(encoding="utf-8-sig",newline="") as f:
                hist=list(csv.DictReader(f))
            for i,row in enumerate(hist,1):
                assert int(row["epoch"])==i and int(row["step"])==454*i
                assert batches.setdefault(i,row["batch_hash"])==row["batch_hash"]
            best=max(hist,key=lambda x:(float(x["bleu4"]),-float(x["val_nll"])))
            assert (int(best["epoch"]),float(best["bleu4"]),float(best["val_nll"]))==(r["best_epoch"],r["bleu4"],r["nll"])
            assert r["weights"]==digest(dest/"best.pt")
            models[r["run"]]=r
    assert len({r['weights'] for r in models.values()})==len(models)==24
    assert SEEDS==(17,29,43,101,151,201,251,301)
    design=dict(seeds=list(SEEDS),models=models,tokenizer=bpe_hash(),split_hashes={
        k:digest(ROOT/f"data/multi30k/{k}.jsonl") for k in ("train","val","test")},
        decode={k:list(x) for k,x in DECODE.items()},batch_size=64,max_len=64,old_plan=digest(REF),
        purpose="Supplement to the earlier three-seed evaluation. Same 1000 test sentences. "
                "Test results were previously known for B and C for seeds 17,29,43. No new selection.",
        primary="Mean paired seed difference S-B, test corpus BLEU-4, beam 4 alpha .6. "
                "Two-sided exact seed sign test ignoring ties. Paired bootstrap of sentences and seeds. "
                "All other contrasts, greedy, lexical diagnoses and probes are descriptive.",
        secondary="All five metrics, both decoders and both splits. Compare S to C and B. "
                  "Repetition, truncation and empty outputs. "
                  "Verify training histories. No tuning or refitting.",
        lag="B/S on val. Original, half lag, one step lag and uniform. BLEU4, fixed-prefix NLL, "
            "repetition, entropy, peak and TV. Compare changes within seed.",
        metrics=list(METRICS),scorer="microsoft/deberta-large-mnli default English F1",
        files={k:digest(ROOT/f"nmt/{k}.py") for k in ("gru","readout_model","transformer","inference","search")})
    assert design["split_hashes"]["test"]==checksum
    path=OUT/"design.json"
    if path.exists():
        assert read(path)==design
    else:
        dump(path,design)
        dump(OUT/"started.json",dict(time=datetime.now().astimezone().isoformat(),design_sha=digest(path),
              device=torch.cuda.get_device_name(),pytorch=str(torch.__version__)))
    assert read(OUT/"started.json")["design_sha"]==digest(path)
    return design


def ref_path(v,s,name):
    beam,alpha=DECODE[name]
    return folder(v,s).parent/"eval"/f"test_b{beam}_a{alpha:g}"/v


def rows_at(p):
    return [json.loads(line) for line in (p/"predictions.jsonl").read_text(encoding="utf8").splitlines()]


def check_output(rows, pairs):
    assert len(rows)==len(pairs)
    assert all((z["line"],z["de"],z["reference"],z["source_words"])==(i,x.de,x.en,len(x.de.split()))
               and x.line==i and type(z["ended"]) is bool and 0<=z["tokens"]<=64
               and (z["ended"] or z["tokens"]==64)
               for i,(z,x) in enumerate(zip(rows,pairs,strict=True),1))


def translate(split,v,s,name,net,meta,pairs,sp,device):
    dest=OUT/split/meta["run"]/name
    marker=dest/"decoded.json"
    if marker.exists():
        info=read(marker)
        assert info["weights"]==meta["weights"] and info["sha256"]==digest(dest/"predictions.jsonl")
        check_output(rows_at(dest),pairs)
        return info
    beam,alpha=DECODE[name]
    rows,sec=predict(net,pairs,sp,64,device,64,beam,alpha)
    check_output(rows,pairs)
    prior=""
    if split=="val" and name=="greedy":
        prior=folder(v,s)
        assert abs(generation_stats(rows)["bleu4"]-meta["bleu4"])<.0001
    elif split=="test" and s in OLD and v in ("B","C"):
        prior=ref_path(v,s,name)
        assert read(prior/"metrics.json")["epoch"]==meta["best_epoch"]
    if prior:
        assert rows==[{k:row[k] for k in rows[0]} for row in rows_at(prior)], (split,v,s,name)
    save_rows(dest,rows)
    info=dict(split=split,variant=v,seed=s,run=meta["run"],decode=name,weights=meta["weights"],
              n=len(rows),seconds=sec,beam=beam,alpha=alpha,
              verified_against=str(prior.relative_to(ROOT)) if prior else "",
              sha256=digest(dest/"predictions.jsonl"))
    dump(marker,info)
    return info


def main():
    torch.set_num_threads(4)
    device=torch.device("cuda")
    plan=freeze()
    print("Frozen 24 checkpoints and paired training histories.",flush=True)
    sp=tokenizer()
    records=[]
    for split,n in SPLITS.items():
        pairs=load_pairs(sp,split)
        assert len(pairs)==n
        for s,v in product(SEEDS,VARIANTS):
            pause()
            net,meta=load(v,s,device)
            assert plan["models"][meta['run']]==meta
            for name in DECODE:
                records.append(translate(split,v,s,name,net,meta,pairs,sp,device))
            del net
            print(datetime.now().strftime("%H:%M:%S"),split,v,s,"decoded",flush=True)
    assert len(records)==96 and sum(x["n"] for x in records)==96672
    assert sum(bool(x["verified_against"]) for x in records)==36
    save_csv(OUT/"decoded.csv",records)


if __name__=="__main__":
    main()
