"""Shared tokenization, sampling and deterministic length bucketing."""
import hashlib
import json
import random
from dataclasses import dataclass
from pathlib import Path

import sentencepiece as spm
import torch
from torch.nn.utils.rnn import pad_sequence

ROOT = Path(__file__).resolve().parents[1]
BPE = ROOT / "models/bpe/joint8192.model"
PAD, UNK, BOS, EOS = range(4)
SIZES = {"train": 29000, "val": 1014, "test": 1000}


def tokenizer():
    sp = spm.SentencePieceProcessor(model_file=str(BPE))
    ids = sp.pad_id(), sp.unk_id(), sp.bos_id(), sp.eos_id()
    if ids != (PAD, UNK, BOS, EOS) or sp.vocab_size() != 8192:
        raise ValueError("Unexpected BPE vocabulary or special IDs")
    return sp


def bpe_hash():
    return hashlib.sha256(BPE.read_bytes()).hexdigest()


@dataclass
class Pair:
    line: int
    de: str
    en: str
    src: torch.Tensor
    target: torch.Tensor


def load_pairs(sp, split, limit=0, seed=17):
    """Sample within one original split. Retain 1-based original line numbers."""
    n = SIZES[split]
    if not 0 <= limit <= n:
        raise ValueError(f"{split} limit must be between 0 and {n}")
    chosen = set(random.Random(seed).sample(range(1, n + 1), limit)) if limit else None
    pairs = []
    with (ROOT / f"data/multi30k/{split}.jsonl").open(encoding="utf-8") as file:
        count = 0
        for count, line in enumerate(file, 1):
            if chosen is not None and count not in chosen:
                continue
            row = json.loads(line)
            de, en = row["de"], row["en"]
            src = torch.tensor([BOS, *sp.encode(de), EOS])
            target = torch.tensor([BOS, *sp.encode(en), EOS])
            pairs.append(Pair(count, de, en, src, target))
    if count != n or len(pairs) != (limit or n):
        raise ValueError(f"Unexpected number of examples in {split}")
    return pairs


def batch_ids(pairs, size, seed=None):
    """Training uses random pools of 20 batches. Evaluation keeps file order."""
    ids = list(range(len(pairs)))
    if seed is None:
        return [ids[i:i+size] for i in range(0, len(ids), size)]
    rng = random.Random(seed)
    rng.shuffle(ids)
    width = size * 20
    groups = []
    for i in range(0, len(ids), width):
        pool = sorted(ids[i:i+width], key=lambda j: len(pairs[j].src))
        groups.extend(pool[k:k+size] for k in range(0, len(pool), size))
    rng.shuffle(groups)
    return groups


def collate(pairs, ids, device):
    selected = [pairs[i] for i in ids]

    def pad(seqs):
        return pad_sequence(seqs, batch_first=True, padding_value=PAD).to(device)

    src = pad([row.src for row in selected])
    # Shift before padding so EOS is a label, never an extra decoder input.
    prefix = pad([row.target[:-1] for row in selected])
    labels = pad([row.target[1:] for row in selected])
    return src, prefix, labels
