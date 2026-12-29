"""Model C. Batch-first pre-norm Transformer with shared input/output weights."""
import math

import torch
from torch import nn
from torch.nn import functional as F


def sinusoidal_positions(length, width):
    pos = torch.arange(length, dtype=torch.float32)[:, None]
    frequency = torch.exp(torch.arange(0, width, 2) * (-math.log(10000) / width))
    phase = pos * frequency
    return torch.stack((phase.sin(), phase.cos()), dim=-1).flatten(1)


class MultiHeadAttention(nn.Module):
    """The boolean mask is [batch, 1, query, key]. True permits attention."""

    def __init__(self, width, heads, dropout):
        super().__init__()
        if width % heads:
            raise ValueError("Model width must be divisible by the head count")
        self.heads = heads
        self.head_dim = width // heads
        self.q = nn.Linear(width, width)
        self.k = nn.Linear(width, width)
        self.v = nn.Linear(width, width)
        self.out = nn.Linear(width, width)
        self.dropout = nn.Dropout(dropout)

    def _split(self, x):
        b, n, _ = x.shape
        return x.reshape(b, n, self.heads, self.head_dim).transpose(1, 2)

    def forward(self, query, memory, allowed):
        q = self._split(self.q(query))
        k = self._split(self.k(memory))
        v = self._split(self.v(memory))
        scores = (q @ k.transpose(-2, -1)) * (self.head_dim ** -0.5)
        # Finite minimum prevents NaNs on padded queries. Remove the resulting
        # uniform mass on entirely masked rows before applying dropout.
        scores = scores.masked_fill(~allowed, torch.finfo(scores.dtype).min)
        weights = scores.softmax(dim=-1, dtype=torch.float32).masked_fill(~allowed, 0)
        mixed = self.dropout(weights.to(v.dtype)) @ v
        merged = mixed.transpose(1, 2).reshape(query.shape)
        return self.out(merged), weights


class Block(nn.Module):
    """One encoder or decoder layer, with normalization before each sublayer."""

    def __init__(self, width, heads, ff_width, dropout, decoder=False):
        super().__init__()
        self.norm_self = nn.LayerNorm(width)
        self.self_attn = MultiHeadAttention(width, heads, dropout)
        if decoder:
            self.norm_cross = nn.LayerNorm(width)
            self.cross_attn = MultiHeadAttention(width, heads, dropout)
        self.norm_ff = nn.LayerNorm(width)
        self.ff = nn.Sequential(nn.Linear(width, ff_width), nn.ReLU(),
                                nn.Dropout(dropout), nn.Linear(ff_width, width))
        self.drop = nn.Dropout(dropout)

    def forward(self, x, self_mask, memory=None, cross_mask=None):
        h = self.norm_self(x)
        x = x + self.drop(self.self_attn(h, h, self_mask)[0])
        cross_weights = None
        if memory is not None:
            h, cross_weights = self.cross_attn(self.norm_cross(x), memory, cross_mask)
            x = x + self.drop(h)
        x = x + self.drop(self.ff(self.norm_ff(x)))
        return x, cross_weights


class Transformer(nn.Module):
    """Three encoder and three decoder layers, with full-prefix decoding."""

    def __init__(self, vocab_size=8192, dropout=0.1):
        super().__init__()
        width, heads, ff_width, length = 256, 4, 512, 512
        self.embedding = nn.Embedding(vocab_size, width, padding_idx=0)
        self.register_buffer("positions", sinusoidal_positions(length, width), persistent=False)
        self.register_buffer("causal", torch.ones(length, length, dtype=torch.bool).tril(),
                             persistent=False)
        self.drop = nn.Dropout(dropout)
        self.encoder = nn.ModuleList(Block(width, heads, ff_width, dropout) for _ in range(3))
        self.decoder = nn.ModuleList(Block(width, heads, ff_width, dropout, decoder=True)
                                     for _ in range(3))
        self.encoder_norm = nn.LayerNorm(width)
        self.decoder_norm = nn.LayerNorm(width)
        for layer in self.modules():
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)
        nn.init.normal_(self.embedding.weight, std=width ** -0.5)
        nn.init.zeros_(self.embedding.weight[0])

    def _embed(self, ids):
        n = ids.size(1)
        if n > self.positions.size(0):
            raise ValueError(f"Sequence length {n} exceeds position table capacity")
        tokens = self.embedding(ids) * math.sqrt(self.embedding.embedding_dim)
        return self.drop(tokens + self.positions[:n])

    def encode(self, src):
        valid = src.ne(0)
        mask = valid[:, None, :, None] & valid[:, None, None, :]
        x = self._embed(src)
        for layer in self.encoder:
            x, _ = layer(x, mask)
        memory = self.encoder_norm(x).masked_fill(~valid.unsqueeze(-1), 0)
        return memory, valid

    def decode(self, tgt_in, state, return_attention=False):
        memory, src_valid = state
        valid = tgt_in.ne(0)
        n = tgt_in.size(1)
        x = self._embed(tgt_in)
        mask = valid[:, None, :, None] & valid[:, None, None, :] & self.causal[:n, :n]
        cross_mask = valid[:, None, :, None] & src_valid[:, None, None, :]
        for layer in self.decoder:
            x, cross_weights = layer(x, mask, memory, cross_mask)
        x = self.decoder_norm(x).masked_fill(~valid.unsqueeze(-1), 0)
        logits = F.linear(x, self.embedding.weight)
        if return_attention:
            return logits, cross_weights.mean(dim=1)
        return logits

    def forward(self, src, tgt_in):
        return self.decode(tgt_in, self.encode(src))
