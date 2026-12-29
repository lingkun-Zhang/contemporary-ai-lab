"""Reproduce the four selected models from fresh checkpoints in three explicit stages."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from tools.prepare import verify

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
SEEDS = (17, 29, 43)
MODELS = "AUBC"
PLAN = RESULTS / "frozen.json"


def execute(module, *args):
    cmd = [sys.executable, "-X", "utf8", "-u", "-m", "nmt." + module, *map(str, args)]
    print(">", *cmd[1:], flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def checkpoints(run, seed, tokenizer_hash):
    """Skip only complete training runs using the requested configuration."""
    cfg = read(run / "run.json")
    spec = dict(models=list(MODELS), seed=seed, train_size=0, val_size=0,
                epochs=30, patience=5, max_len=64, batch_size=64, smoothing=.1,
                gru_lr=.0005, gru_dropout=.3, transformer_lr=.0005,
                transformer_dropout=.1, warmup=1000)
    if any(cfg[k] != v for k, v in spec.items()):
        raise ValueError(f"Different configuration in {run}. Use a clean results directory.")
    if [r["model"] for r in read(run / "summary.json")] != list(MODELS):
        raise ValueError(f"Partial training in {run}. Preserve it separately before retrying.")
    records = []
    for name in MODELS:
        folder = run / name
        info = read(folder / "config.json")
        best = read(folder / "best.json")
        if (info["name"], info["seed"], info["bpe_hash"]) != (name, seed, tokenizer_hash):
            raise ValueError(f"Unexpected model or tokenizer in {folder}")
        records.append(dict(seed=seed, model=name, epoch=best["epoch"], run=run.name,
                            sha256=digest(folder / "best.pt")))
    return records


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["train", "validate", "test"])
    p.add_argument("--cpu", action="store_true", help="Disable CUDA, including for BERTScore")
    args = p.parse_args()
    if args.cpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    verify()
    bpe = digest(ROOT / "models/bpe/joint8192.model")
    runs = {seed: RESULTS / f"alt_s{seed}" for seed in SEEDS}
    plan = dict(tokenizer_sha256=bpe, primary=dict(beam=4, alpha=.6),
                secondary=dict(beam=1, alpha=0), batch_size=64, max_len=64, checkpoints=[])
    for seed, run in runs.items():
        if args.stage == "train" and not run.exists():
            execute("train", "--run", run, "--seed", seed, "--models", *MODELS,
                    "--gru-lr", .0005, "--transformer-dropout", .1)
        if not (run / "summary.json").is_file():
            p.error(f"Missing training results at {run}. Run train with a fresh output folder.")
        plan["checkpoints"].extend(checkpoints(run, seed, bpe))
    if args.stage == "train":
        return
    if args.stage == "test" and (not PLAN.exists() or read(PLAN) != plan):
        p.error("First run validate. The checkpoints must match the validated selection.")
    if PLAN.exists() and read(PLAN) != plan:
        p.error("Results disagree with the frozen selection. Preserve this run separately.")
    split = "val" if args.stage == "validate" else "test"
    for seed, run in runs.items():
        execute("evaluate", "--run", run, "--split", split, "--beam", 1, 4, "--alpha", .6)
        execute("report", "--run", run)
        if split == "val":
            execute("diagnostics", "--run", run)
    from nmt.aggregate import summarize
    summarize(runs, split, RESULTS / split)
    if split == "val":
        execute("inspect_attention", "--run", runs[17], "--line", 79, 230, 939)
        PLAN.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
