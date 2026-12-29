"""Common model construction, objectives and runtime settings."""
import json
import random
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from .data import PAD
from .gru import GRUSeq2Seq
from .transformer import Transformer

NAMES = {"A": "GRU-Final", "U": "GRU-Mean", "B": "GRU-Dot", "C": "Transformer", "S": "GRU-Scaled"}


def build(name, dropout):
    if name == "C":
        return Transformer(dropout=dropout)
    if name == "S":
        from .readout_model import Readout
        return Readout(name, dropout)
    return GRUSeq2Seq(name, dropout=dropout)


def seed_all(seed):
    random.seed(seed)
    torch.manual_seed(seed)


def clock(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter()


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def objective(logits, labels, smoothing=0., reduction="mean"):
    return F.cross_entropy(logits.flatten(0, 1), labels.flatten(), ignore_index=PAD,
                           label_smoothing=smoothing, reduction=reduction)


def update(model, batch, opt, smoothing):
    src, prefix, labels = batch
    opt.zero_grad(set_to_none=True)
    loss = objective(model(src, prefix), labels, smoothing)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    opt.step()
    return loss.detach(), norm.detach()
