"""Post-hoc validation-only attention timing probe on fixed GRU-B checkpoints."""
import argparse
import hashlib
import json
import math
import re
from pathlib import Path
from statistics import mean, stdev

import torch
from torch import nn
from torch.nn import functional as F

from .data import ROOT, collate, load_pairs, tokenizer
from .diagnostics import repeated_phrase, write_csv
from .inference import restore, save_rows, validate

SEEDS = (17, 29, 43)
# None denotes a separate frozen uniform-readout control, including the first step.
CONDITIONS = {"original": 0., "half_lag": .5, "one_step_lag": 1., "uniform": None}


def mix_weights(weights, valid, lag):
    """Lag uses the unmodified previous row, never the previously mixed row."""
    if lag is None:
        uniform = valid.to(weights.dtype) / valid.sum(-1, keepdim=True)
        return uniform[:, None, :].expand_as(weights)
    if not 0 <= lag <= 1:
        raise ValueError("Expected a lag coefficient in [0,1]")
    # Copy the first row to avoid wraparound and preserve the first decision.
    previous = torch.cat((weights[:, :1], weights[:, :-1]), dim=1)
    return (1 - lag) * weights + lag * previous


class DelayedReadout(nn.Module):
    """Reuse B's encoder, GRUs, fusion and output projection without changing parameters."""

    def __init__(self, model, lag):
        super().__init__()
        if model.mode != "B" or model.training:
            raise ValueError("Expected attention GRU B in evaluation mode")
        self.base = model
        self.lag = lag
        self.eval()

    def encode(self, src):
        return self.base.encode(src)

    def decode(self, prefix, state, return_attention=False):
        m = self.base
        memory, initial, valid = state
        hidden = initial.transpose(0, 1).contiguous()
        lower, _ = m.decoder[0](m._embed(prefix), hidden[:1])
        query, _ = m.decoder[1](m.dropout(lower), hidden[1:])
        scores = torch.bmm(query, memory.transpose(1, 2))
        scores = scores.masked_fill(~valid[:, None, :], -torch.inf)
        weights = scores.softmax(dim=-1, dtype=torch.float32).to(query.dtype)
        weights = mix_weights(weights, valid, self.lag)
        context = torch.bmm(weights, memory)
        # Only the source readout changes. The query remains at the current step.
        fused = torch.tanh(m.fusion(torch.cat((query, context), dim=-1)))
        logits = F.linear(m.dropout(fused), m.embedding.weight)
        return (logits, weights) if return_attention else logits

    def forward(self, src, prefix):
        return self.decode(prefix, self.encode(src))


@torch.inference_mode()
def check_probe(probe, src, prefix):
    state = probe.encode(src)
    logits, weights = probe.decode(prefix, state, return_attention=True)
    if tuple(weights.shape) != (*prefix.shape, src.shape[1]):
        raise ValueError("Wrong attention shape")
    if not torch.isfinite(logits).all() or not torch.isfinite(weights).all() or (weights < 0).any():
        raise ValueError("Non-finite logits or invalid attention weights")
    torch.testing.assert_close(weights.sum(-1), torch.ones_like(prefix, dtype=weights.dtype))
    if weights.masked_select(~state[2][:, None, :]).count_nonzero():
        raise ValueError("Nonzero attention to padded source")
    if probe.lag == 0:
        reference = probe.base.decode(prefix, state)
        torch.testing.assert_close(logits, reference, rtol=0, atol=0)


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def adjacent_word(text):
    """Separate exploratory measure. A single adjacent word pair suffices."""
    words = re.findall(r"[^\W_]+(?:['’][^\W_]+)*", text.casefold())
    return any(a == b for a, b in zip(words, words[1:]))


def review_adjacent(out):
    results = []
    for condition in CONDITIONS:
        for seed in SEEDS:
            path = out / f"s{seed}" / condition / "predictions.jsonl"
            with path.open(encoding="utf-8") as stream:
                rows = [json.loads(s) for s in stream]
            if [r["line"] for r in rows] != list(range(1, 1015)):
                raise ValueError(f"{path}: expected complete ordered validation predictions")
            results.append(dict(condition=condition, seed=seed, count=len(rows),
                                adjacent=sum(adjacent_word(r["hypothesis"]) for r in rows),
                                reference_adjacent=sum(adjacent_word(r["reference"]) for r in rows)))
    write_csv(out / "adjacent.csv", list(results[0]), results)


def run(results, out, device):
    sp = tokenizer()
    pairs = load_pairs(sp, "val")
    probe_batch = collate(pairs, list(range(64)), device)
    selection = results / "frozen.json"
    locked = {e["seed"]: e for e in load_json(selection)["checkpoints"]
              if e["model"] == "B"} if selection.exists() else {}
    output = []
    out.mkdir(exist_ok=True, parents=True)
    for seed in SEEDS:
        folder = results / f"alt_s{seed}" / "B"
        checkpoint = folder / "best.pt"
        sha = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        if selection.exists() and locked[seed]["sha256"] != sha:
            raise ValueError(f"{seed}: checkpoint differs from frozen selection")
        base, cfg = restore(checkpoint, device)
        if (cfg["name"], cfg["seed"], cfg["lr"], cfg["val_size"], cfg["batch_size"], cfg["max_len"]) != (
                "B", seed, .0005, 1014, 64, 64):
            raise ValueError("Unexpected checkpoint configuration")
        saved = [json.loads(line) for line in (folder / "predictions.jsonl").read_text(encoding="utf-8").splitlines()]
        best = load_json(folder / "best.json")
        for name, lag in CONDITIONS.items():
            probe = DelayedReadout(base, lag)
            check_probe(probe, *probe_batch[:2])
            metrics, rows = validate(probe, pairs, sp, cfg["batch_size"], device, cfg["max_len"])
            if not all(math.isfinite(metrics[k]) for k in ("val_nll", "bleu4", "length_ratio")):
                raise ValueError("Non-finite validation result")
            if lag == 0:
                if rows != saved or not math.isclose(metrics["val_nll"], best["val_nll"], abs_tol=1e-6):
                    raise ValueError(f"{seed}: zero-lag output differs from stored baseline")
            record = dict(seed=seed, epoch=cfg["best_epoch"], condition=name, lag=lag,
                          count=len(rows), bleu4=metrics["bleu4"], val_nll=metrics["val_nll"],
                          length_ratio_13a=metrics["length_ratio"],
                          repeated=sum(bool(repeated_phrase(r["hypothesis"])) for r in rows),
                          truncated=metrics["truncated"], empty=metrics["empty"],
                          same_as_original=sum(r["hypothesis"] == s["hypothesis"]
                                               for r, s in zip(rows, saved, strict=True)),
                          checkpoint_sha256=sha)
            output.append(record)
            save_rows(out / f"s{seed}" / name, rows)
            print(seed, name, f'BLEU {record["bleu4"]:.3f}, NLL {record["val_nll"]:.3f}', flush=True)
    write_csv(out / "by_seed.csv", list(output[0]), output)
    summary = []
    for name in CONDITIONS:
        group = [r for r in output if r["condition"] == name]
        summary.append(dict(condition=name, bleu4_mean=mean(r["bleu4"] for r in group),
                            bleu4_sd=stdev(r["bleu4"] for r in group),
                            val_nll_mean=mean(r["val_nll"] for r in group),
                            length_ratio_mean=mean(r["length_ratio_13a"] for r in group),
                            repeated_total=sum(r["repeated"] for r in group),
                            truncated_total=sum(r["truncated"] for r in group),
                            empty_total=sum(r["empty"] for r in group)))
    write_csv(out / "summary.csv", list(summary[0]), summary)
    review_adjacent(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    torch.set_num_threads(4)
    run(args.results, args.out or args.results / "attention_lag", torch.device(args.device))
