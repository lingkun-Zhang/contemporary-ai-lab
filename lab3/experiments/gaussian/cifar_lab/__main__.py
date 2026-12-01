"""Run from the project folder: python -m cifar_lab --help."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="CIFAR-10 research lab: reproducible, validation-selected training")
    commands = parser.add_subparsers(dest="command", required=True)
    train_cmd = commands.add_parser("train", help="Train without loading the test set")
    train_cmd.add_argument("--config", required=True)
    train_cmd.add_argument("--seed", type=int, default=0)
    train_cmd.add_argument("--run-name")
    train_cmd.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    for key in ["epochs", "batch-size", "workers", "threads"]:
        train_cmd.add_argument(f"--{key}", type=int)
    train_cmd.add_argument("--synthetic", action="store_true", help="Explicit fake-data diagnostic, ineligible for final results")
    train_cmd.add_argument("--limit-train", type=int)
    train_cmd.add_argument("--limit-val", type=int)
    train_cmd.add_argument("--resume", help="Resume last.pt with the identical config, seed and data settings")
    commands.add_parser("download", help="Download and verify official CIFAR-10")
    plot = commands.add_parser("plot", help="Regenerate loss/accuracy curves from saved history")
    plot.add_argument("run")
    status = commands.add_parser("status", help="Read saved run status")
    status.add_argument("run", nargs="?")
    validate = commands.add_parser("validate", help="Evaluate a best model on validation data only")
    validate.add_argument("--run", required=True)
    validate.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    freeze = commands.add_parser("freeze", help="Freeze completed full-data runs before any final test evaluation")
    freeze.add_argument("--runs", nargs="+", required=True)
    freeze.add_argument("--output", default="study_manifest.json")
    evaluate = commands.add_parser("evaluate", help="Evaluate an unchanged frozen manifest on the final test set")
    evaluate.add_argument("--manifest", required=True)
    evaluate.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()
    from .common import PROJECT_ROOT, read_json
    if args.command == "train":
        from .config import load_config
        from .trainer import train
        overrides = {key: getattr(args, key) for key in ["epochs", "batch_size", "workers", "threads"]}
        config = load_config(args.config, overrides)
        print(train(config, args.seed, args.run_name, args.device, args.synthetic,
                    args.limit_train, args.limit_val, args.resume), flush=True)
    elif args.command == "download":
        from .data import download_official
        print(download_official(PROJECT_ROOT / "data"))
    elif args.command == "plot":
        from .evaluation import plot_training_history
        directory = Path(args.run)
        plot_training_history(directory / "history.csv", directory)
    elif args.command == "status":
        paths = [Path(args.run) / "run.json"] if args.run else sorted((PROJECT_ROOT / "runs").glob("*/run.json"))
        for path in paths:
            item = read_json(path)
            print(json.dumps({k: item.get(k) for k in ["name", "status", "epoch", "best_epoch", "best_val_accuracy", "diagnostic", "updated_utc"]}, ensure_ascii=False))
    elif args.command == "validate":
        from .study import validation_evaluate
        print(json.dumps(validation_evaluate(args.run, args.device), ensure_ascii=False, indent=2))
    elif args.command == "freeze":
        from .study import freeze_runs
        print(json.dumps(freeze_runs(args.runs, args.output), ensure_ascii=False, indent=2))
    elif args.command == "evaluate":
        from .study import evaluate_manifest
        print(json.dumps(evaluate_manifest(args.manifest, args.device), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
