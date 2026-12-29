"""Paired sentence bootstrap for differences in validation corpus BLEU-4."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from sacrebleu.metrics import BLEU
from .diagnostics import BUCKETS, bucket

MODELS = "AUBC"
CONTRASTS = ("U-A", "B-U", "B-A", "C-B")
SEED, RESAMPLES = 17, 1000


def sentence_counts(metric, hyps, refs):
    """Use SacreBLEU's own tokenizer and clipping. Never average sentence scores."""
    counts = []
    for hyp, ref in zip(hyps, refs, strict=True):
        item = metric.corpus_score([hyp], [[ref]])
        counts.append([item.sys_len, item.ref_len, *item.counts, *item.totals])
    return np.asarray(counts, dtype=np.int64)


def corpus_bleu(counts):
    system, reference, *ngrams = counts.sum(axis=0).tolist()
    return BLEU.compute_bleu(ngrams[:4], ngrams[4:], system, reference,
                             smooth_method="exp").score


def load_aligned(run, setting, *, with_source=False):
    if not setting.startswith("val_") or Path(setting).name != setting:
        raise ValueError("Use a validation folder name such as val_b1_a0")
    index_file = run / "indices.json"
    ids = json.loads(index_file.read_text(encoding="utf-8"))["val"] if index_file.exists() else None
    keys, systems, epochs = None, {}, {}
    for model in MODELS:
        best = json.loads((run / model / "best.json").read_text(encoding="utf-8"))
        epochs[model] = best["epoch"]
        folder = run / "eval" / setting / model
        with (folder / "predictions.jsonl").open(encoding="utf-8") as f:
            rows = [json.loads(line) for line in f]
        current = [(r["line"], r["de"], r["reference"]) for r in rows]
        if keys is None:
            lines = [row[0] for row in current]
            if not lines or len(set(lines)) != len(lines) or (ids is not None and lines != ids):
                raise ValueError("Missing, duplicated or misordered validation rows")
            keys = current
        elif current != keys:
            raise ValueError(f"{model}: validation line, source or reference mismatch")
        metrics_file = folder / "metrics.json"
        if metrics_file.exists():
            info = json.loads(metrics_file.read_text(encoding="utf-8"))
            if (info["model"], info["split"], info["epoch"]) != (model, "val", best["epoch"]):
                raise ValueError(f"{model}: predictions and checkpoint metadata disagree")
        systems[model] = [r["hypothesis"] for r in rows]
    data = [row[2] for row in keys], systems, epochs
    return (*data, [row[1] for row in keys]) if with_source else data


def interval(point, draws):
    lo, hi = np.percentile(draws, [2.5, 97.5]).tolist()
    return dict(delta=point, ci95=[lo, hi], contains_zero=lo <= 0 <= hi)


def length_contrasts(source, counts):
    """Stratified paired bootstrap, keeping each length group's size fixed."""
    groups = np.asarray([bucket(len(text.split())) for text in source])
    rng = np.random.default_rng(SEED)
    report, samples = {}, {}
    for name in BUCKETS:
        idx = np.flatnonzero(groups == name)
        if not len(idx):
            continue
        draws = rng.choice(idx, size=(RESAMPLES, len(idx)))
        values = {}
        for code in "AUB":
            values[code] = np.array([corpus_bleu(counts[code][ids]) for ids in draws])
        report[name] = dict(count=len(idx))
        samples[name] = {}
        for baseline in "AU":
            label = "B-" + baseline
            point = corpus_bleu(counts["B"][idx]) - corpus_bleu(counts[baseline][idx])
            samples[name][label] = values["B"] - values[baseline]
            report[name][label] = interval(point, samples[name][label])
    short, long = BUCKETS[0], BUCKETS[-1]
    if short in samples and long in samples:
        report["long_minus_short"] = {
            k: interval(report[long][k]["delta"] - report[short][k]["delta"],
                        samples[long][k] - samples[short][k]) for k in samples[short]}
    return report


def compare(run, setting="val_b1_a0"):
    refs, systems, epochs, source = load_aligned(run, setting, with_source=True)
    metric = BLEU(max_ngram_order=4, smooth_method="exp", tokenize="13a")
    # One common set of indices for every model, including repeated sentence IDs.
    draws = np.random.default_rng(SEED).integers(len(refs), size=(RESAMPLES, len(refs)))
    points, scores, counts = {}, {}, {}
    for model, hyps in systems.items():
        counts[model] = stats = sentence_counts(metric, hyps, refs)
        points[model] = metric.corpus_score(hyps, [refs]).score
        if not math.isclose(points[model], corpus_bleu(stats), abs_tol=1e-10):
            raise RuntimeError(f"{model}: pooled counts disagree with corpus BLEU")
        scores[model] = np.array([corpus_bleu(stats[ids]) for ids in draws])
    comparisons = {}
    for label in CONTRASTS:
        left, right = label.split("-")
        comparisons[label] = interval(points[left] - points[right], scores[left] - scores[right])
    return dict(setting=setting, count=len(refs), seed=SEED, resamples=RESAMPLES,
                BLEU_signature=str(metric.get_signature()), best_epochs=epochs,
                bleu4=points, comparisons=comparisons,
                by_source_length=length_contrasts(source, counts),
                method="Paired sentence bootstrap, 95% percentile intervals in corpus BLEU-4 points. "
                       "Length contrasts resample within German whitespace word-count groups. "
                       "long_minus_short compares the BLEU difference at >=14 vs <=8 words.",
                limitation="Fixed predictions on validation data used for checkpoint selection. "
                           "Descriptive intervals cover sentence sampling only, excluding training "
                           "and model selection variability. No multiple-comparison adjustment.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--setting", default="val_b1_a0")
    args = parser.parse_args()
    result = compare(args.run, args.setting)
    path = args.run / f"paired_{args.setting}.json"
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    print(path)
    for name, item in result["comparisons"].items():
        lo, hi = item["ci95"]
        print(f"{name} {item['delta']:+.3f} [{lo:+.3f}, {hi:+.3f}]")


if __name__ == "__main__":
    main()
