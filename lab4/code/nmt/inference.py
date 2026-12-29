"""Deterministic decoding, un-smoothed validation NLL and aligned output."""
import json

import torch
from sacrebleu.metrics import BLEU

from .core import build, clock, objective
from .data import EOS, PAD, batch_ids, bpe_hash, collate
from .search import generate


def restore(path, device):
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    if ckpt["bpe_hash"] != bpe_hash():
        raise ValueError("Checkpoint trained with a different tokenizer.")
    model = build(ckpt["name"], ckpt["dropout"])
    model.load_state_dict(ckpt.pop("weights"))
    return model.to(device).eval(), ckpt


@torch.inference_mode()
def predict(model, pairs, sp, size, device, max_len, beam=1, alpha=0.0):
    model.eval()
    output = []
    timings = 0.
    for ids in batch_ids(pairs, size):
        src, _, _ = collate(pairs, ids, device)
        start = clock(device)
        decoded = generate(model, src, max_len=max_len, beam=beam, alpha=alpha)
        timings += clock(device) - start
        for i, tokens in zip(ids, decoded.tolist(), strict=True):
            finished = EOS in tokens
            ids_out = tokens[:tokens.index(EOS)] if finished else tokens
            row = pairs[i]
            output.append(dict(line=row.line, de=row.de, reference=row.en,
                               hypothesis=sp.decode(ids_out), ended=finished,
                               tokens=len(ids_out), source_words=len(row.de.split())))
    return output, timings


def generation_stats(rows):
    refs = [r["reference"] for r in rows]
    hyps = [r["hypothesis"] for r in rows]
    score = BLEU().corpus_score(hyps, [refs])
    return dict(bleu4=score.score, length_ratio=score.sys_len / score.ref_len,
                truncated=sum(not r["ended"] for r in rows),
                empty=sum(not h.strip() for h in hyps), unique=len(set(hyps)))


@torch.inference_mode()
def validate(model, pairs, sp, size, device, max_len):
    model.eval()
    start = clock(device)
    total = torch.zeros((), device=device, dtype=torch.float64)
    for ids in batch_ids(pairs, size):
        src, prefix, labels = collate(pairs, ids, device)
        total += objective(model(src, prefix), labels, reduction="sum")
    nll = total.item() / sum(len(r.target) - 1 for r in pairs)
    teacher_time = clock(device) - start
    rows, latency = predict(model, pairs, sp, size, device, max_len)
    stats = dict(val_nll=nll, val_seconds=teacher_time, decode_seconds=latency,
                 **generation_stats(rows))
    return stats, rows


def save_rows(directory, rows):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "predictions.jsonl").open("w", encoding="utf-8") as out:
        for row in rows:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
    with (directory / "predictions.txt").open("w", encoding="utf-8") as out:
        for row in rows:
            out.write(row["hypothesis"] + "\n")
