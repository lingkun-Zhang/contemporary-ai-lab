"""Learn one fixed train batch from scratch, then check unrestricted greedy decoding."""
import argparse
import torch
from sacrebleu.metrics import BLEU

from .core import NAMES, build, objective, seed_all, update, write_json
from .data import EOS, PAD, ROOT, collate, load_pairs, tokenizer


def check(name, examples, batch, sp, steps):
    from .search import generate
    seed_all(17)
    model = build(name, 0.).to(batch[0].device)
    opt = torch.optim.Adam(model.parameters(), lr=0.002 if name != "C" else 0.001,
                           fused=batch[0].is_cuda)
    src, prefix, labels = batch
    trace = {}
    for i in range(steps):
        model.train()
        loss, norm = update(model, batch, opt, 0.)
        if i == 0 or (i + 1) % 25 == 0 or i + 1 == steps:
            trace[i + 1] = [loss.item(), norm.item()]
            if loss.item() < 0.01:
                break
    model.eval()
    with torch.no_grad():
        logits = model(src, prefix)
        final_loss = objective(logits, labels).item()
        accuracy = ((logits.argmax(-1) == labels) & labels.ne(PAD)).sum() / labels.ne(PAD).sum()
        tokens = generate(model, src, max_len=labels.size(1) + 8).tolist()
    hyps = [sp.decode(t[:t.index(EOS)] if EOS in t else t) for t in tokens]
    refs = [x.en for x in examples]
    bleu = BLEU().corpus_score(hyps, [refs]).score
    exact = sum(a == b for a, b in zip(hyps, refs))
    result = dict(params=sum(p.numel() for p in model.parameters() if p.requires_grad),
                  steps=i+1, train_loss_grad_norm=trace, final_nll=final_loss,
                  token_accuracy=accuracy.item(), exact_strings=exact, train_bleu4=bleu,
                  ended=sum(EOS in t for t in tokens), example=[refs[0], hyps[0]])
    print(name, result, flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=250)
    parser.add_argument("--models", nargs="+", choices=list(NAMES), default=list("AUBC"))
    args = parser.parse_args()
    if args.steps <= 0:
        parser.error("steps must be positive")
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sp = tokenizer()
    examples = load_pairs(sp, "train", 32)
    batch = collate(examples, range(len(examples)), device)
    results = {}
    for name in args.models:
        results[name] = check(name, examples, batch, sp, args.steps)
    write_json(ROOT / "results/overfit32.json", results)
    if any(r["final_nll"] > 0.2 or r["train_bleu4"] < 85 for r in results.values()):
        raise SystemExit("Some models did not memorize the small batch. Inspect overfit32.json.")


if __name__ == "__main__":
    main()
