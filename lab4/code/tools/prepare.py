"""Download pinned snapshots, verify originals and fit joint BPE on train only."""
import argparse
import csv
import re
from collections import Counter
import hashlib
import json
from pathlib import Path
from statistics import mean, quantiles

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/multi30k"
MODEL = ROOT / "models/deberta-large-mnli"
DATA_REV = "4589883f3d09d4ef6361784e03f0ead219836469"
MODEL_REV = "7296194b9009373def4f7c5dad292651e4b5cf4e"
SIZES = {"train": 29000, "val": 1014, "test": 1000}
# Small git files use their blob object IDs. LFS files use SHA-256.
OBJECTS = {
    DATA: {
        "train.jsonl": "f173230762dde4c8f478e9f93dddc075fa2a4bb3",
        "val.jsonl": "d583e2078e7eb1947c2abc8f53e0835720b54c97",
        "test.jsonl": "ff23cdf3e1ad4d09cada541f78cfc49410db6ebd",
        "README.md": "35e3c821824afd4f512860740462998ec3894bf6",
    },
    MODEL: {
        "README.md": "288be9cdccb273b8cacdad772d49d10822e28ef9",
        "config.json": "6c9d2ed40c51a61de316577d0defa29b2c6c2c3b",
        "merges.txt": "226b0752cac7789c48f0cb3ec53eda48b7be36cc",
        "vocab.json": "c3972d7e638fc3560500bc0bd5bd2d18291eb79e",
        "tokenizer_config.json": "efd16ae3cb656c5ffd4d21193daf24794aafb0d7",
        "bpe_encoder.bin": "e7c6f9eecb461c01e09c00656ccf3e27944b9e74bfe29e51632b13d3cd9d6c8e",
        "pytorch_model.bin": "3abd875c9e6dd137a689a1fa1a433f0c2d6bc7462afc42a0095878f88f23be87",
    },
}


def download():
    from huggingface_hub import snapshot_download
    for folder, repo_id, kind, revision in (
            (DATA, "bentrevett/multi30k", "dataset", DATA_REV),
            (MODEL, "microsoft/deberta-large-mnli", "model", MODEL_REV)):
        snapshot_download(repo_id=repo_id, repo_type=kind, revision=revision,
                          local_dir=str(folder), allow_patterns=list(OBJECTS[folder]))


def verify():
    files = {}
    for folder, checks in OBJECTS.items():
        for name, oid in checks.items():
            path = folder / name
            size = path.stat().st_size
            with path.open("rb") as stream:
                sha = hashlib.file_digest(stream, "sha256").hexdigest()
            obj = sha
            if len(oid) == 40:
                obj = hashlib.sha1(f"blob {size}\0".encode() + path.read_bytes()).hexdigest()
            if obj != oid:
                raise ValueError(f"Failed integrity check on {path}")
            files[path.relative_to(ROOT).as_posix()] = dict(bytes=size, sha256=sha)
    return files


def read_split(split):
    with (DATA / f"{split}.jsonl").open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    if len(rows) != SIZES[split]:
        raise ValueError(f"Unexpected {split} size")
    for i, row in enumerate(rows, 1):
        if set(row) != {"de", "en"} or any(not s.strip() for s in row.values()):
            raise ValueError(f"Invalid pair at {split}:{i}")
    return rows


def context_counts(rows):
    """Sentence co-occurrence for three preselected contexts, without inferring alignment."""
    selected = [r for r in rows if re.search(r"\bhält\b", r["de"], re.I)]
    forms = dict(hold=r"hold|holding|holds|held", stop=r"stop|stops|stopping|stopped",
                 give=r"give|gives|giving|gave")
    for noun in ("", "Fahrzeug", "Sandwich", "Präsentation"):
        subset = [r for r in selected if not noun or re.search(rf"\b{noun}\b", r["de"], re.I)]
        result = dict(verb="hält", noun=noun or "any", sentences=len(subset))
        for lemma, pattern in forms.items():
            result[lemma] = sum(bool(re.search(rf"\b(?:{pattern})\b", r["en"], re.I)) for r in subset)
        yield result


def main():
    import sentencepiece as spm

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true",
                        help="Fetch missing files before verifying and fitting the BPE")
    if parser.parse_args().download:
        download()
    result = dict(dataset_revision=DATA_REV, model_revision=MODEL_REV,
                  files=verify(), sentencepiece=spm.__version__)
    train, val = read_split("train"), read_split("val")
    read_split("test")  # Only structural checks. Never use for vocabulary fitting.
    result["split_sizes"] = SIZES
    lengths = [len(x["de"].split()) for x in train]
    q = quantiles(lengths, n=4, method="inclusive")
    result["train_de_whitespace_quartiles"] = q
    buckets = Counter(sum(len(x["de"].split()) > b for b in q) for x in val)
    result["val_quartile_counts"] = [buckets[i] for i in range(4)]
    out = ROOT / "models/bpe"
    out.mkdir(parents=True, exist_ok=True)
    prefix = out / "joint8192"
    spm.SentencePieceTrainer.train(
        sentence_iterator=(row[k] for row in train for k in ("de", "en")),
        model_prefix=str(prefix), model_type="bpe", vocab_size=8192,
        character_coverage=1.0, normalization_rule_name="identity",
        shuffle_input_sentence=False, num_threads=1, minloglevel=2,
        pad_id=0, unk_id=1, bos_id=2, eos_id=3,
    )
    tokenizer = spm.SentencePieceProcessor(model_file=str(prefix.with_suffix(".model")))
    result["joint_bpe_size"] = tokenizer.vocab_size()
    for lang in ("de", "en"):
        vocab = set(w for r in train for w in r[lang].split())
        words = [r[lang].split() for r in val]
        bpe = [tokenizer.encode(r[lang]) for r in val]
        result["val_" + lang] = {
            "whitespace_oov_token_count": sum(w not in vocab for s in words for w in s),
            "whitespace_token_count": sum(map(len, words)),
            "whitespace_sentences_with_oov": sum(any(w not in vocab for w in s) for s in words),
            "bpe_unk_count": sum(s.count(tokenizer.unk_id()) for s in bpe),
            "bpe_token_count": sum(map(len, bpe)),
            "bpe_sentences_with_unk": sum(tokenizer.unk_id() in s for s in bpe),
            "bpe_mean_length": mean(map(len, bpe)),
        }
    text = json.dumps(result, indent=2, ensure_ascii=False)
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results/audit.json").write_text(text + "\n", encoding="utf-8")
    contexts = list(context_counts(train))
    with (ROOT / "results/train_contexts.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(contexts[0]))
        writer.writeheader()
        writer.writerows(contexts)
    print(text)


if __name__ == "__main__":
    main()
