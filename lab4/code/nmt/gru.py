"""Matched GRU baselines differing only in how they read the encoder."""

import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class GRUSeq2Seq(nn.Module):
    """A: final state, U: uniform average, B: global Luong dot attention.

    Inputs are right-padded [batch, time] token IDs. The decoder's GRU consumes
    target embeddings only, so all training contexts can be computed together.
    """

    def __init__(self, mode, vocab_size=8192, dropout=0.3):
        super().__init__()
        if mode not in ("A", "U", "B"):
            raise ValueError("GRU mode must be A, U or B")
        self.mode = mode
        self.multiplier = 1.
        self.embedding = nn.Embedding(vocab_size, 256, padding_idx=0)
        self.scale = math.sqrt(self.embedding.embedding_dim)
        nn.init.normal_(self.embedding.weight, std=1 / self.scale)
        with torch.no_grad():
            self.embedding.weight[0].zero_()
        self.dropout = nn.Dropout(dropout)
        # Explicit inter-layer dropout avoids a Windows/cu126 shutdown crash
        # reproduced with nn.GRU(num_layers=2, dropout>0) during GPU training.
        self.encoder = nn.ModuleList(nn.GRU(n, 224, batch_first=True, bidirectional=True)
                                     for n in (256, 448))
        self.decoder = nn.ModuleList(nn.GRU(n, 448, batch_first=True) for n in (256, 448))
        self.fusion = nn.Linear(896, 256)

    def _embed(self, ids):
        # Scale inputs only. The same unscaled matrix projects to vocabulary logits.
        return self.dropout(self.embedding(ids) * self.scale)

    def encode(self, src):
        valid = src.ne(0)
        lengths = valid.sum(dim=1).cpu()
        packed = pack_padded_sequence(self._embed(src), lengths, batch_first=True,
                                      enforce_sorted=False)
        lower, first = self.encoder[0](packed)
        # Retain the PackedSequence metadata and batch permutation.
        encoded, last = self.encoder[1](lower._replace(data=self.dropout(lower.data)))
        memory, _ = pad_packed_sequence(encoded, batch_first=True, total_length=src.size(1))
        # Each GRU returns [direction, batch, hidden]. Use both true
        # endpoints of each layer, including the reverse direction at position 0.
        initial = torch.cat((first, last), dim=0).transpose(0, 1).reshape(src.size(0), 2, 448)
        return memory, initial, valid

    def decode(self, tgt_in, state, return_attention=False):
        memory, initial, valid = state
        hidden = initial.transpose(0, 1).contiguous()
        lower, _ = self.decoder[0](self._embed(tgt_in), hidden[:1])
        query, _ = self.decoder[1](self.dropout(lower), hidden[1:])
        attention = None
        if self.mode == "A":
            context = initial[:, -1:, :].expand_as(query)
        elif self.mode == "U":
            weights = valid.to(memory.dtype) / valid.sum(dim=1, keepdim=True)
            context = torch.bmm(weights[:, None, :], memory).expand_as(query)
            attention = weights[:, None, :].expand(-1, query.size(1), -1)
        else:
            scores = torch.bmm(query, memory.transpose(1, 2))
            if self.multiplier != 1.:
                scores = scores * self.multiplier
            scores = scores.masked_fill(~valid[:, None, :], float("-inf"))
            attention = scores.softmax(dim=-1, dtype=torch.float32).to(query.dtype)
            context = torch.bmm(attention, memory)
        fused = torch.tanh(self.fusion(torch.cat((query, context), dim=-1)))
        logits = F.linear(self.dropout(fused), self.embedding.weight)
        if return_attention:
            return logits, attention
        return logits

    def forward(self, src, tgt_in):
        return self.decode(tgt_in, self.encode(src))
