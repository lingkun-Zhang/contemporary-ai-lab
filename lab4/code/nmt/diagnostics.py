"""CPU-only analysis of validation predictions, grouped by source length."""
import argparse
import csv
import json
import re
from pathlib import Path

from sacrebleu.metrics import BLEU

BUCKETS = ("≤8", "9–11", "12–13", "≥14")
EXAMPLE_FIELDS = ("setting", "model", "line", "source_words", "bucket", "truncated",
                  "empty", "repeated_phrase", "reference_phrase", "de", "reference", "hypothesis")


def bucket(length):
    return BUCKETS[sum(length > limit for limit in (8, 11, 13))]


def repeated_phrase(text):
    """First 1–4 word unit repeated at least three times in immediate succession."""
    words = re.findall(r"[^\W_]+(?:['’][^\W_]+)*", text.casefold())
    for i in range(len(words) - 2):
        for width in range(1, min(4, (len(words) - i) // 3) + 1):
            unit = words[i:i + width]
            if words[i:i + 3 * width] == unit * 3:
                return " ".join(unit)
    return ""


def annotate(row):
    n = len(row["de"].split())
    return dict(line=row["line"], source_words=n, bucket=bucket(n),
                truncated=not row["ended"], empty=not row["hypothesis"].strip(),
                repeated_phrase=repeated_phrase(row["hypothesis"]),
                reference_phrase=repeated_phrase(row["reference"]),
                de=row["de"], reference=row["reference"], hypothesis=row["hypothesis"])


def summarize(rows):
    # Pool n-gram counts across the entire bucket. Empty outputs stay in place.
    bleu, ratio = None, None
    if rows:
        score = BLEU(tokenize="13a").corpus_score(
            [r["hypothesis"] for r in rows], [[r["reference"] for r in rows]])
        bleu, ratio = score.score, score.sys_len / score.ref_len
    hyp = {r["line"] for r in rows if r["repeated_phrase"]}
    ref = {r["line"] for r in rows if r["reference_phrase"]}
    return {"count": len(rows), "BLEU-4": bleu, "length_ratio_13a": ratio,
            "truncated": sum(r["truncated"] for r in rows),
            "empty": sum(r["empty"] for r in rows),
            "repeated": len(hyp), "reference_repeated": len(ref),
            "both_repeated": len(hyp & ref), "hyp_only_repeated": len(hyp - ref)}


def write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def diagnose(run, out):
    ids = json.loads((run / "indices.json").read_text(encoding="utf-8"))["val"]
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("Expected unique validation line IDs")
    summaries, examples = [], []
    original = None
    for path in sorted((run / "eval").glob("val_*/*/predictions.jsonl")):
        with path.open(encoding="utf-8") as file:
            rows = [annotate(json.loads(line)) for line in file]
        if [r["line"] for r in rows] != ids:
            raise ValueError(f"Validation order or count differs from indices.json in {path}")
        pairs = [(r["de"], r["reference"]) for r in rows]
        if original is None:
            original = pairs
        elif pairs != original:
            raise ValueError(f"Source or reference mismatch in {path}")
        system = dict(setting=path.parent.parent.name, model=path.parent.name)
        for name in ("overall", *BUCKETS):
            group = rows if name == "overall" else [r for r in rows if r["bucket"] == name]
            summaries.append(dict(**system, bucket=name, **summarize(group)))
        examples.extend(dict(**system, **r) for r in rows if
                        r["truncated"] or r["empty"] or r["repeated_phrase"] or r["reference_phrase"])
    if not summaries:
        raise ValueError("No validation predictions found. Run nmt.evaluate first.")
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "diagnostics.csv", list(summaries[0]), summaries)
    write_csv(out / "diagnostic_examples.csv", EXAMPLE_FIELDS, examples)
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, help="Defaults to the run directory")
    args = parser.parse_args()
    out = args.out or args.run
    stats = diagnose(args.run, out)
    print(f"{len(stats)} summaries. See {out}/diagnostics.csv and diagnostic_examples.csv")


if __name__ == "__main__":
    main()
