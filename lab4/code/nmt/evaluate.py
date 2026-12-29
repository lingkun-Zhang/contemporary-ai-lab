"""Reload best checkpoints and score their generated translations offline."""
import argparse
import json
import math
from pathlib import Path

import torch
from tools.evaluate import bert_f1, metrics

from .core import NAMES, write_json
from .data import load_pairs, tokenizer
from .inference import generation_stats, predict, restore, save_rows


def search_settings(widths, exponents):
    """Decode greedy only once even when several beam penalties are requested."""
    if (not widths or not exponents or min(widths) < 1
            or any(a < 0 or not math.isfinite(a) for a in exponents)
            or len(set(widths)) != len(widths)
            or len({f"{a:g}" for a in exponents}) != len(exponents)):
        raise ValueError("Use distinct positive beam widths and finite nonnegative alphas")
    return [(width, alpha) for width in widths
            for alpha in ([0.] if width == 1 else exponents)]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--models", nargs="+", choices=list(NAMES))
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.add_argument("--beam", type=int, nargs="+", default=[1],
                   help="Widths to evaluate, e.g. 1 4 (greedy and beam)")
    p.add_argument("--alpha", type=float, nargs="+", default=[0.],
                   help="Length exponents for widths > 1, e.g. 0 0.6")
    p.add_argument("--batch-size", type=int, help="Default is the original validation batch size")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu",
                   help="Translation device (BERTScore selects its device by default)")
    args = p.parse_args()
    try:
        settings = search_settings(args.beam, args.alpha)
    except ValueError as exc:
        p.error(str(exc))
    if args.batch_size is not None and args.batch_size < 1:
        p.error("Use a positive batch size")
    torch.set_num_threads(4)
    device = torch.device(args.device)
    config = json.loads((args.run / "run.json").read_text(encoding="utf-8"))
    models = args.models or config["models"]
    if not set(models).issubset(config["models"]) or len(models) != len(set(models)):
        p.error("Specify unique models from this run")
    sp = tokenizer()
    is_val = args.split == "val"
    pairs = load_pairs(sp, args.split, config["val_size"] if is_val else 0, config["data_seed"])
    if is_val:
        indices = json.loads((args.run / "indices.json").read_text(encoding="utf-8"))["val"]
        if [x.line for x in pairs] != indices:
            raise ValueError("Validation row IDs no longer match the training run.")
    size = args.batch_size or config["batch_size"]
    groups, hypotheses, references = [], [], []
    for name in models:
        model, info = restore(args.run / name / "best.pt", device)
        if info["name"] != name:
            raise ValueError("Mismatched checkpoint name")
        for width, alpha in settings:
            rows, seconds = predict(model, pairs, sp, size, device, info["max_len"], width, alpha)
            stats = generation_stats(rows)
            report = dict(model=name, split=args.split, epoch=info["best_epoch"],
                          parameters=info["parameters"], beam=width, alpha=alpha,
                          max_len=info["max_len"], batch_size=size, decode_seconds=seconds,
                          ms_per_sentence=1000 * seconds / len(rows),
                          truncated=stats["truncated"], empty=stats["empty"], unique=stats["unique"])
            if is_val and width == 1:
                old = (args.run / name / "predictions.jsonl").read_text(encoding="utf-8")
                saved = [json.loads(line) for line in old.splitlines()]
                if [(r["line"], r["de"], r["reference"]) for r in saved] != [
                        (r["line"], r["de"], r["reference"]) for r in rows]:
                    raise ValueError("Validation source, reference or order differs from training")
                report["reload_matches"] = sum(r["hypothesis"] == s["hypothesis"]
                                               for r, s in zip(rows, saved, strict=True))
            folder = args.run / "eval" / f"{args.split}_b{width}_a{alpha:g}" / name
            save_rows(folder, rows)
            print(f"{name} beam={width}  BLEU-4={stats['bleu4']:.2f}  "
                  f"cap={stats['truncated']}  {seconds:.2f}s", flush=True)
            hypotheses.extend(r["hypothesis"] for r in rows)
            references.extend(r["reference"] for r in rows)
            groups.append((folder, report, rows))
        del model

    # Evaluate the independent sentence pairs together so DeBERTa loads only once.
    # No IDF or rescaling. Corpus-level metrics are always separate per system.
    if device.type == "cuda":
        torch.cuda.empty_cache()
    print(f"Scoring {len(hypotheses)} pairs with local DeBERTa...", flush=True)
    f1 = bert_f1(hypotheses, references)
    if not torch.isfinite(f1).all():
        raise ValueError("Non-finite BERTScore")
    for i, (folder, report, rows) in enumerate(groups):
        group = slice(i * len(rows), (i + 1) * len(rows))
        report.update(metrics(hypotheses[group], references[group], f1[group]))
        for row, score in zip(rows, f1[group].tolist(), strict=True):
            row["bert_f1"] = score
        save_rows(folder, rows)
        write_json(folder / "metrics.json", report)
        print(f"{report['model']} beam={report['beam']}  "
              f"ROUGE-L={report['ROUGE-L_F1']:.4f}  BERTScore={report['BERTScore_F1']:.4f}",
              flush=True)


if __name__ == "__main__":
    main()
