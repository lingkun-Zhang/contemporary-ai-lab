"""Train matched Multi30k models with one shared set of batches."""
import argparse
import csv
import hashlib
import math
from pathlib import Path

import torch

from .core import NAMES, build, clock, seed_all, update, write_json
from .data import batch_ids, bpe_hash, collate, load_pairs, tokenizer
from .inference import save_rows, validate


def learning_rate(peak, warmup, step):
    if not warmup:
        return peak
    return peak * min(step / warmup, math.sqrt(warmup / step))


def train_epoch(model, pairs, opt, epoch, device, cfg):
    model.train()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = clock(device)
    groups = batch_ids(pairs, cfg["batch_size"], cfg["seed"] + epoch - 1)
    src_slots = tgt_slots = src_count = tgt_count = 0
    losses, norms = [], []
    for k, ids in enumerate(groups, 1):
        step = (epoch - 1) * len(groups) + k
        lr = learning_rate(cfg["lr"], cfg["warmup"], step)
        opt.param_groups[0]["lr"] = lr
        batch = collate(pairs, ids, device)
        n = sum(len(pairs[i].target) - 1 for i in ids)
        src_count += sum(len(pairs[i].src) for i in ids)
        src_slots += batch[0].numel()
        tgt_count += n
        tgt_slots += batch[2].numel()
        loss, norm = update(model, batch, opt, cfg["smoothing"])
        losses.append(loss * n)
        norms.append(norm)
    seconds = clock(device) - started
    norms = torch.stack(norms)
    order_hash = hashlib.sha256(str(groups).encode()).hexdigest()[:16]
    peak = torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else None
    return dict(epoch=epoch, step=step, lr=lr, train_loss=torch.stack(losses).sum().item() / tgt_count,
                grad_norm=norms.mean().item(), grad_max=norms.max().item(),
                clip_fraction=(norms > 1.).float().mean().item(),
                train_seconds=seconds, target_tokens_sec=tgt_count / seconds,
                peak_train_mib=peak, src_pad=1-src_count/src_slots, tgt_pad=1-tgt_count/tgt_slots,
                target_tokens=tgt_count, batch_hash=order_hash)


def fit(name, args, train, val, sp, device):
    directory = args.run / name
    directory.mkdir(parents=True, exist_ok=False)
    seed_all(args.seed)
    is_c = name == "C"
    rate = args.transformer_lr if is_c else args.gru_lr
    drop = args.transformer_dropout if is_c else args.gru_dropout
    model = build(name, drop).to(device)
    cfg = dict(name=name, description=NAMES[name], dropout=drop, lr=rate,
               warmup=args.warmup if is_c else 0, smoothing=args.smoothing,
               seed=args.seed, data_seed=args.data_seed, bpe_hash=bpe_hash(),
               train_size=len(train), val_size=len(val), max_len=args.max_len,
               batch_size=args.batch_size, epochs=args.epochs, patience=args.patience,
               parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
               betas=[0.9, 0.98 if is_c else 0.999])
    write_json(directory / "config.json", cfg)
    opt = torch.optim.Adam(model.parameters(), lr=rate, betas=tuple(cfg["betas"]),
                           fused=device.type == "cuda")
    best_key, best_epoch, total = (-math.inf, -math.inf), 0, 0.
    print(f"{name} {NAMES[name]}  parameters={cfg['parameters']:,}  lr={rate}  dropout={drop}", flush=True)
    with (directory / "history.csv").open("w", encoding="utf-8", newline="") as log:
        for epoch in range(1, args.epochs + 1):
            row = train_epoch(model, train, opt, epoch, device, cfg)
            stats, predictions = validate(model, val, sp, args.batch_size, device, args.max_len)
            row.update(stats)
            total += row["train_seconds"]
            row["cumulative_train_sec"] = total
            key = (stats["bleu4"], -stats["val_nll"])
            if not all(math.isfinite(x) for x in (*key, row["train_loss"])):
                raise FloatingPointError(row)
            if epoch == 1:
                writer = csv.DictWriter(log, fieldnames=row.keys())
                writer.writeheader()
            writer.writerow(row)
            log.flush()
            print(f"{name} {epoch:02d}/{args.epochs} train={row['train_loss']:.3f} "
                  f"val_nll={row['val_nll']:.3f} BLEU4={row['bleu4']:.2f} "
                  f"cap/empty={row['truncated']}/{row['empty']} train={row['train_seconds']:.1f}s "
                  f"decode={row['decode_seconds']:.1f}s", flush=True)
            if key > best_key:
                best_key, best_epoch = key, epoch
                candidate = directory / "candidate.pt"
                torch.save(dict(**cfg, best_epoch=epoch, val_bleu4=key[0],
                                weights=model.state_dict()), candidate)
                candidate.replace(directory / "best.pt")
                save_rows(directory, predictions)
                write_json(directory / "best.json", row)
            if args.patience and epoch - best_epoch >= args.patience:
                break
    return dict(model=name, best_epoch=best_epoch, val_bleu4=best_key[0],
                val_nll=-best_key[1], epochs_run=epoch, train_seconds=total)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True, help="A new directory for this experiment")
    p.add_argument("--models", nargs="+", choices=list(NAMES), default=list("AUBC"))
    p.add_argument("--train-size", type=int, default=0, help="0 selects the full train split")
    p.add_argument("--val-size", type=int, default=0, help="0 selects the full validation split")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--patience", type=int, default=5, help="0 disables early stopping")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--data-seed", type=int, default=17)
    p.add_argument("--max-len", type=int, default=64)
    p.add_argument("--gru-lr", type=float, default=5e-4)
    p.add_argument("--transformer-lr", type=float, default=5e-4)
    p.add_argument("--warmup", type=int, default=1000, help="Transformer warmup steps")
    p.add_argument("--gru-dropout", type=float, default=0.3)
    p.add_argument("--transformer-dropout", type=float, default=0.1)
    p.add_argument("--smoothing", type=float, default=0.1)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    if args.run.exists():
        p.error("Choose a new --run path to preserve previous results")
    if (min(args.batch_size, args.epochs, args.max_len, args.gru_lr, args.transformer_lr) <= 0
            or min(args.patience, args.warmup) < 0 or args.max_len > 512
            or not all(0 <= x < 1 for x in (args.gru_dropout, args.transformer_dropout, args.smoothing))
            or len(set(args.models)) != len(args.models)):
        p.error("Check model names, sizes, training rates and dropout/smoothing options")
    device = torch.device(args.device)
    torch.set_num_threads(4)
    sp = tokenizer()
    train = load_pairs(sp, "train", args.train_size, args.data_seed)
    val = load_pairs(sp, "val", args.val_size, args.data_seed)
    args.run.mkdir(parents=True)
    write_json(args.run / "run.json", dict(vars(args), run=args.run.name,
               pytorch=str(torch.__version__), cuda=torch.version.cuda,
               hardware=torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"))
    write_json(args.run / "indices.json", dict(train=[x.line for x in train], val=[x.line for x in val]))
    print(f"{len(train)} train / {len(val)} validation | {device} | {args.run}", flush=True)
    summary = []
    for name in args.models:
        summary.append(fit(name, args, train, val, sp, device))
        write_json(args.run / "summary.json", summary)


if __name__ == "__main__":
    main()
