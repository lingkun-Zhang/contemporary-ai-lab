"""Summarize three paired runs and bootstrap differences in corpus BLEU-4."""
from statistics import mean, stdev

import numpy as np
from sacrebleu.metrics import BLEU

from .diagnostics import BUCKETS, annotate, bucket, summarize as diagnose, write_csv
from .paired import CONTRASTS, MODELS, RESAMPLES, SEED, corpus_bleu, interval, sentence_counts
from .report import read

METRICS = ("BLEU-1", "BLEU-2", "BLEU-4", "ROUGE-L_F1", "BERTScore_F1")


def bootstrap(counts, indices, draws):
    """Column zero is the observed estimate, the rest follow the common draws."""
    return np.array([corpus_bleu(counts[indices])] + [corpus_bleu(counts[idx]) for idx in draws])


def paired(setting, label, samples):
    """Keep training seeds paired and share every sentence draw across all seeds."""
    averaged = np.mean(samples, axis=0)
    ci = interval(averaged[0], averaged[1:])
    return dict(setting=setting, contrast=label, delta=ci["delta"],
                lower=ci["ci95"][0], upper=ci["ci95"][1], contains_zero=ci["contains_zero"])


def grouped_lengths(source, counts, seeds):
    """B minus U in strata fixed from the training split, primary decoder only."""
    rng = np.random.default_rng(SEED)
    groups = np.array([bucket(len(s.split())) for s in source])
    rows, gaps = [], {}
    for group in BUCKETS:
        ids = np.flatnonzero(groups == group)
        if not len(ids):
            continue
        draws = rng.choice(ids, size=(RESAMPLES, len(ids)))
        scores = {(s, m): bootstrap(counts[s, m], ids, draws) for s in seeds for m in "BU"}
        gaps[group] = np.array([scores[s, "B"] - scores[s, "U"] for s in seeds])
        means = {m: mean(corpus_bleu(counts[s, m][ids]) for s in seeds) for m in MODELS}
        rows.append(dict(count=len(ids), **means, **paired(group, "B-U", gaps[group])))
    first, last = BUCKETS[0], BUCKETS[-1]
    if first in gaps and last in gaps:
        rows.append(paired("long_minus_short", "B-U", gaps[last] - gaps[first]))
    return rows


def summarize(runs, split, out):
    import json
    from tools.prepare import read_split
    if split not in ("val", "test"):
        raise ValueError("Choose val or test")
    pairs = read_split(split)
    seeds = list(runs)
    if len(seeds) < 2:
        raise ValueError("Use at least two independent seeds to estimate a standard deviation")
    expected = [(i, p["de"], p["en"]) for i, p in enumerate(pairs, 1)]
    n = len(pairs)
    metric = BLEU(tokenize="13a", smooth_method="exp")
    draws = np.random.default_rng(SEED).integers(n, size=(RESAMPLES, n))
    main, greedy = f"{split}_b4_a0.6", f"{split}_b1_a0"
    summaries, intervals, details = [], [], []
    estimates, by_length = {}, {}
    for setting in (main, greedy):
        records = {}
        for seed, run in runs.items():
            for model in MODELS:
                folder = run / "eval" / setting / model
                info = read(folder / "metrics.json")
                if (info["split"], info["count"], info["model"], info["epoch"]) != (
                        split, n, model, read(run / model / "best.json")["epoch"]):
                    raise ValueError(f"Checkpoint metadata mismatch in {folder}")
                if f"{split}_b{info['beam']}_a{info['alpha']:g}" != setting:
                    raise ValueError(f"Decoder mismatch in {folder}")
                with (folder / "predictions.jsonl").open(encoding="utf-8") as f:
                    rows = [json.loads(line) for line in f]
                if [(r["line"], r["de"], r["reference"]) for r in rows] != expected:
                    raise ValueError(f"Sentence order or text mismatch in {folder}")
                counts = sentence_counts(metric, [r["hypothesis"] for r in rows], [p["en"] for p in pairs])
                values = bootstrap(counts, np.arange(n), draws)
                if not np.isclose(values[0], info["BLEU-4"], rtol=0, atol=1e-9):
                    raise ValueError(f"Different corpus BLEU-4 in {folder}")
                records[seed, model] = info
                estimates[setting, seed, model] = values
                if setting == main:
                    by_length[seed, model] = counts
                diagnostics = diagnose([annotate(row) for row in rows])
                details.append(dict(setting=setting, seed=seed, **info, repeated=diagnostics["repeated"]))
        for model in MODELS:
            for key in METRICS:
                scores = [records[s, model][key] for s in seeds]
                if not np.isfinite(scores).all():
                    raise ValueError(f"Invalid score for {setting} {model} {key}")
                per_seed = {f"s{s}": v for s, v in zip(seeds, scores)}
                summaries.append(dict(setting=setting, model=model, metric=key,
                                      **per_seed, mean=mean(scores), sample_sd=stdev(scores)))
        for label in CONTRASTS:
            left, right = label.split("-")
            gaps = [estimates[setting, s, left] - estimates[setting, s, right] for s in seeds]
            intervals.append(paired(setting, label, gaps))
    for model in MODELS:
        gains = [estimates[main, s, model] - estimates[greedy, s, model] for s in seeds]
        intervals.append(paired("beam_minus_greedy", model, gains))
    lengths = grouped_lengths([p["de"] for p in pairs], by_length, seeds)
    out.mkdir(parents=True, exist_ok=True)
    for key, table in [("summary", summaries), ("scores", details),
                       ("intervals", intervals), ("length_effect", lengths)]:
        write_csv(out / f"{key}.csv", list(table[0]), table)
    print(f"Wrote {split} summaries and paired bootstrap intervals to {out}")
