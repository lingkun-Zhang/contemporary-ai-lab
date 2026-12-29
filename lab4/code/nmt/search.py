"""Batch-first translation with one encoder call per batch and full-prefix decoding."""

import math

import torch

PAD, BOS, EOS = 0, 2, 3


def _next_logits(model, prefix, state):
    # A clone also releases the potentially large [batch, time, vocab] storage.
    logits = model.decode(prefix, state)[:, -1, :].clone()
    logits[:, PAD] = -torch.inf
    logits[:, BOS] = -torch.inf
    return logits


@torch.inference_mode()
def generate(model, src, max_len=64, beam=1, alpha=0.0):
    """Return [batch, steps] token IDs without BOS, padded after the first EOS.

    Set the model to eval mode before calling. An output missing EOS reached
    max_len. Length normalization only affects beam search, never greedy.
    """
    if max_len < 1 or beam < 1 or alpha < 0 or not math.isfinite(alpha):
        raise ValueError("max_len and beam must be positive, alpha finite and nonnegative")
    batch = src.size(0)
    state = model.encode(src)
    if beam == 1:
        prefix = src.new_full((batch, 1), BOS)
        done = torch.zeros(batch, dtype=torch.bool, device=src.device)
        for _ in range(max_len):
            next_id = _next_logits(model, prefix, state).argmax(-1)
            next_id.masked_fill_(done, PAD)
            prefix = torch.cat((prefix, next_id[:, None]), dim=1)
            done |= next_id.eq(EOS)
            if done.all():
                break
        return prefix[:, 1:]

    # State is solely a function of the source, shared by all beams for a row.
    state = tuple(x.repeat_interleave(beam, dim=0) for x in state)
    rows = torch.arange(batch, device=src.device)
    prefix = src.new_full((batch, beam, 1), BOS)
    logp = torch.full((batch, beam), -torch.inf, device=src.device)
    logp[:, 0] = 0
    best = logp.new_full((batch,), -torch.inf)
    result = src.new_full((batch, max_len), PAD)
    max_penalty = ((5 + max_len) / 6) ** alpha

    for length in range(1, max_len + 1):
        logits = _next_logits(model, prefix.flatten(0, 1), state)
        vocab = logits.size(-1)
        step = logits.log_softmax(-1, dtype=torch.float32).view(batch, beam, vocab)
        candidates = step + logp.unsqueeze(-1)

        # All live candidates have equal length. Rank by raw log P, banking a
        # completed translation only if its EOS was among the top beam choices.
        eos_logp, parent = candidates[:, :, EOS].max(dim=1)
        candidates[:, :, EOS] = -torch.inf
        logp, index = candidates.flatten(1).topk(beam, dim=1)
        score = eos_logp / (((5 + length) / 6) ** alpha)
        update = (eos_logp >= logp[:, -1]) & (score > best)
        best = torch.where(update, score, best)
        result[:, :length - 1] = torch.where(
            update[:, None], prefix[rows, parent, 1:], result[:, :length - 1]
        )
        result[:, length - 1] = torch.where(update, EOS, PAD)

        parents = index // vocab
        prefix = torch.cat((prefix[rows[:, None], parents], (index % vocab).unsqueeze(-1)), dim=-1)
        # Log probabilities can only decrease. Even the largest allowed length
        # penalty cannot rescue a live candidate below this bound.
        if (best >= logp[:, 0] / max_penalty).all():
            break

    # At the length cap, retain an unfinished winner without inventing an EOS.
    live_wins = logp[:, 0] / max_penalty > best
    return torch.where(live_wins[:, None], prefix[:, 0, 1:], result[:, :length])
