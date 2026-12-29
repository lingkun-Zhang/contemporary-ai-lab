"""Offline scoring of detokenized English translations, or the two PDF examples."""
import argparse
import hashlib
import json
import os
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
ROOT = Path(__file__).resolve().parents[1]
MODEL = "microsoft/deberta-large-mnli"
WEIGHTS = ROOT / "models" / "deberta-large-mnli"
SHA256 = "3abd875c9e6dd137a689a1fa1a433f0c2d6bc7462afc42a0095878f88f23be87"
PDF_HYP = ["The cat sits on the mat.", "A man is playing guitar."]
PDF_REF = ["A cat is sitting on the mat.", "Someone plays a guitar."]


def bert_f1(hyps, refs):
    from bert_score import score
    from bert_score.utils import model2layers

    with (WEIGHTS / "pytorch_model.bin").open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != SHA256:
            raise ValueError("Unexpected DeBERTa weights. Check SHA-256.")
    # File paths are not keys in model2layers. Look up the package's default by ID.
    _, _, f1 = score(hyps, refs, model_type=str(WEIGHTS),
                     num_layers=model2layers[MODEL], lang="en")
    return f1


def metrics(hyps, refs, f1):
    from rouge_score.rouge_scorer import RougeScorer
    from sacrebleu.metrics import BLEU

    if not refs or len(hyps) != len(refs) or len(f1) != len(refs):
        raise ValueError("Check prediction and reference lengths")
    result = {"count": len(refs)}
    for n in (1, 2, 4):
        metric = BLEU(max_ngram_order=n)
        corpus = metric.corpus_score(hyps, [refs])
        result[f"BLEU-{n}"] = corpus.score
    result["BLEU_signature"] = str(metric.get_signature())
    result["length_ratio_13a"] = corpus.sys_len / corpus.ref_len
    result["BP"] = corpus.bp
    rouge = RougeScorer(["rougeL"])
    result["ROUGE-L_F1"] = sum(rouge.score(r, h)["rougeL"].fmeasure
                                for r, h in zip(refs, hyps)) / len(refs)
    result["BERTScore_F1"] = f1.mean().item()
    result["backbone"] = MODEL
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, help="UTF-8, one prediction per line")
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.predictions:
        file = ROOT / "data" / "multi30k" / f"{args.split}.jsonl"
        with file.open(encoding="utf-8") as src:
            refs = [json.loads(row)["en"] for row in src]
        hyps = args.predictions.read_text(encoding="utf-8-sig").splitlines()
        if len(hyps) != len(refs):
            parser.error(f"Expected {len(refs)} lines, got {len(hyps)}")
        name = args.split
    else:
        hyps, refs, name = PDF_HYP, PDF_REF, "PDF page 6 example only"
    f1 = bert_f1(hyps, refs)
    result = {"source": name, **metrics(hyps, refs, f1)}
    if not args.predictions:
        result["sample_F1"] = f1.tolist()
        if abs(result["BERTScore_F1"] - 0.879202663898468) > 1e-4:
            raise ValueError(f"Example differs from page 6: {result}")
    output = json.dumps(result, ensure_ascii=False, indent=2)
    print(output)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(output + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
