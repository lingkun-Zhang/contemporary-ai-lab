"""Compare source padding for the same shuffled training examples before and after bucketing."""
import random

from nmt.data import batch_ids, load_pairs, tokenizer


def pad_percent(lengths, groups):
    assert sorted(j for g in groups for j in g) == list(range(len(lengths)))
    capacity = sum(len(g) * max(lengths[j] for j in g) for g in groups)
    return 100 * (1 - sum(lengths) / capacity)


if __name__ == "__main__":
    train = load_pairs(tokenizer(), "train")
    lengths = [len(p.src) for p in train]
    order = list(range(len(train)))
    random.Random(17).shuffle(order)
    shuffled = [order[i:i+64] for i in range(0, len(order), 64)]
    grouped = batch_ids(train, 64, seed=17)
    print(f"Random: {pad_percent(lengths, shuffled):.2f}%")
    print(f"Length buckets: {pad_percent(lengths, grouped):.2f}%")
