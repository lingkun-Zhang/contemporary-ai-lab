"""Run the ablations and eight-seed supplementary analyses in dependency order."""
import argparse
import os

from replay import ROOT, RESULTS, SEEDS as OLD, execute, read, digest
from tools.prepare import verify

EXTRA = (101, 151, 201, 251, 301)
PHASES = {
    "tune": (),
    "plots": ("paper_curves", "paper_length", "attention_lag", "case_maps"),
    "train8": (),
    "score8": ("final8", "final8_score", "final8_results"),
    "lag": ("final8_lag", "closing_perturb", "closing_summary", "closing_context"),
    "copy": ("closing_immediate", "closing_immediate_summary"),
    "restore": ("closing_events", "closing_restore", "closing_restore_summary"),
    "adaptive": ("closing_adaptive", "closing_adaptive_eval", "closing_adaptive_detail"),
}


def fit(tag, seed, names, lr=.0005, drop=.1):
    path = RESULTS / f"{tag}_s{seed}"
    if not path.exists():
        execute("train", "--run", path, "--seed", seed, "--models", *names,
                "--gru-lr", lr, "--transformer-dropout", drop)
    if not (path / "summary.json").is_file():
        raise ValueError(f"Incomplete run {path}. Preserve it separately before restarting.")
    cfg = read(path / "run.json")
    expected = dict(seed=seed, models=list(names), train_size=0, val_size=0, epochs=30,
                    patience=5, max_len=64, batch_size=64, smoothing=.1, gru_lr=lr,
                    gru_dropout=.3, transformer_lr=.0005, transformer_dropout=drop, warmup=1000)
    if any(cfg[k] != v for k,v in expected.items()):
        raise ValueError(f"Different configuration: {path}")
    if [r["model"] for r in read(path / "summary.json")] != list(names):
        raise ValueError(f"Incomplete run {path}. Preserve it separately before restarting.")
    for v in names:
        info = read(path/v/"config.json")
        assert info["bpe_hash"] == digest(ROOT / "models/bpe/joint8192.model")
        assert (path/v/"best.pt").is_file() and info["name"] == v
        print(tag, seed, v, "validation BLEU-4", read(path/v/"best.json")["bleu4"], flush=True)


def run(phase):
    print("Stage", phase, flush=True)
    if phase=="tune":
        for s in OLD:
            fit("base", s, "AUB", lr=.001)
        fit("drop", 17, "C", drop=.3)
        # Compare alpha using the initial GRU recipe and the original C.
        for tag, models in [("base", "AUB"), ("alt", "C")]:
            execute("evaluate", "--run", RESULTS / f"{tag}_s17", "--models", *models,
                    "--split", "val", "--beam", 4, "--alpha", 0, .6)
        execute("evaluate", "--run", RESULTS / "drop_s17", "--split", "val", "--beam", 1)
        execute("diagnostics", "--run", RESULTS / "drop_s17")
    if phase=="train8":
        for s in OLD + EXTRA:
            if s in EXTRA:
                fit("extra", s, "BC")
            fit("scale", s, "S")
    for module in PHASES[phase]:
        execute(module)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stages", choices=tuple(PHASES), nargs="+")
    parser.add_argument("--cpu", action="store_true", help="Use CPU for tune and plots")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Use regular Python so integrity checks remain active.")
    if args.cpu:
        os.environ["CUDA_VISIBLE_DEVICES"]="-1"
    if any(p not in ("tune", "plots") for p in args.stages):
        import torch
        if not torch.cuda.is_available():
            parser.error("Eight-seed supplementary pipeline requires CUDA. Use the main pipeline on CPU.")
    verify()
    for stage in args.stages:
        run(stage)


if __name__ == "__main__":
    main()
