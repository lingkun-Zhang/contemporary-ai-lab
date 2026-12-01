"""Shared training loop; validation selects weights, test data is never loaded."""
from __future__ import annotations

import csv
import logging
import math
import os
import random
import re
import shutil
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from .common import PROJECT_ROOT, environment_snapshot, read_json, seed_everything, source_fingerprint, utc_now, write_json
from .data import ImageDataset, load_arrays, prepare_split, seed_worker
from .geometry import GeometryDataset, gaussian_definition, geometry_definition
from .models import build_model, count_parameters

HISTORY_FIELDS = ["epoch", "train_loss", "train_accuracy", "val_loss", "val_accuracy", "lr", "seconds", "optimizer_steps", "skipped_amp_steps", "geometry_plan_sha256"]


@contextmanager
def run_lock(directory):
    """OS-released byte lock prevents simultaneous writes to a run, even on resume."""
    path = Path(directory) / ".training.lock"
    stream = path.open("a+b")
    stream.seek(0, 2)
    if stream.tell() == 0:
        stream.write(b"0")
        stream.flush()
    stream.seek(0)
    try:
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        stream.close()
        raise RuntimeError("Another process is writing this run.") from exc
    try:
        yield
    finally:
        stream.seek(0)
        if os.name == "nt":
            msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
        stream.close()


def save_checkpoint(path, payload):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def balanced_limit(indices, labels, limit):
    if limit is None:
        return indices
    if limit < 10 or limit % 10 or limit > len(indices):
        raise ValueError("Diagnostic sample limits must be multiples of ten within the split size.")
    return np.sort(np.concatenate([indices[labels[indices] == c][:limit // 10] for c in range(10)]))


def choose_device(requested="auto"):
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable.")
    return torch.device(requested)


def _rng_state(generator):
    return dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                loader=generator.get_state())


def _restore_rng(state, generator):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if torch.cuda.is_available() and state["cuda"] is not None:
        torch.cuda.set_rng_state_all([x.cpu() for x in state["cuda"]])
    generator.set_state(state["loader"].cpu())


def _epoch(model, loader, device, criterion, optimizer=None, scaler=None, amp=False):
    training = optimizer is not None
    model.train(training)
    total_loss, correct, total, steps, skipped = 0.0, 0, 0, 0, 0
    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for images, labels, _ in loader:
            images = images.to(device, non_blocking=True)
            if device.type == "cuda":
                images = images.contiguous(memory_format=torch.channels_last)
            labels = labels.to(device, non_blocking=True)
            if training:
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                logits = model(images)
                loss = criterion(logits, labels)
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError("Non-finite loss; run stopped without publishing invalid metrics.")
            if training:
                previous_scale = scaler.get_scale()
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                was_skipped = scaler.get_scale() < previous_scale
                skipped += int(was_skipped)
                steps += int(not was_skipped)
            total_loss += float(loss.detach()) * len(labels)
            correct += int((logits.argmax(1) == labels).sum())
            total += len(labels)
    if total == 0:
        raise ValueError("An empty data loader cannot be evaluated.")
    return total_loss / total, correct / total, steps, skipped


def train(config, seed=0, run_name=None, device="auto", synthetic=False,
          limit_train=None, limit_val=None, resume=None):
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**32:
        raise ValueError("Training seed must be an integer in [0, 2**32).")
    torch.set_num_threads(config["threads"])
    seed_everything(seed, config["deterministic"])
    device = choose_device(device)
    diagnostic = bool(synthetic or limit_train is not None or limit_val is not None)
    name = run_name or f"{config['name']}_seed{seed}"
    if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
        raise ValueError("Run names may contain only letters, digits, underscores and hyphens.")
    if resume:
        checkpoint_path = Path(resume).resolve()
        directory = checkpoint_path.parent
    else:
        directory = (PROJECT_ROOT / config["output_root"] / name).resolve()
        directory.mkdir(parents=True, exist_ok=False)
    with run_lock(directory):
        return _train_locked(config, seed, directory, device, diagnostic, synthetic, limit_train, limit_val, resume)


def _train_locked(config, seed, directory, device, diagnostic, synthetic, limit_train, limit_val, resume):
    logger = logging.getLogger(f"cifar_lab.{directory.name}")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s %(message)s")
    for handler in [logging.StreamHandler(sys.stdout), logging.FileHandler(directory / "console.log", encoding="utf-8")]:
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    source_sha = source_fingerprint(training_only=True)
    metadata = {
        "name": directory.name, "seed": seed, "config": config, "diagnostic": diagnostic,
        "synthetic": synthetic, "limit_train": limit_train, "limit_val": limit_val,
        "data_source": "SYNTHETIC_DIAGNOSTIC_NOT_CIFAR" if synthetic else "official_CIFAR10_verified_md5",
        "source_sha256": source_sha, "device": str(device), "pid": os.getpid(),
        "status": "preparing", "started_utc": utc_now(), "test_data_accessed": False,
        "selection_rule": "maximum validation accuracy; ties: minimum validation loss",
        "history_note": "Training metrics use augmented images and training mode; validation uses deterministic transforms and eval mode.",
    }
    resume_validated = not bool(resume)
    try:
        data_root = (PROJECT_ROOT / config["data_root"]).resolve()
        logger.info("Preparing %s on %s (test data is not loaded)", metadata["data_source"], device)
        x, y, _, _ = load_arrays(data_root, synthetic=synthetic)
        train_idx, val_idx, mean, std, signature = prepare_split(data_root, x, y, config["split_seed"], synthetic)
        train_idx = balanced_limit(train_idx, y, limit_train)
        val_idx = balanced_limit(val_idx, y, limit_val)
        train_set = GeometryDataset(x, y, train_idx, mean, std, config["augment"], config["cutout_length"],
                                    arm=config["geometry_arm"], gaussian_rgb_std=config["gaussian_rgb_std"])
        val_set = ImageDataset(x, y, val_idx, mean, std)
        generator = torch.Generator().manual_seed(seed)
        common_loader = dict(batch_size=config["batch_size"], num_workers=config["workers"],
                             pin_memory=device.type == "cuda", worker_init_fn=seed_worker)
        train_loader = DataLoader(train_set, shuffle=True, generator=generator, **common_loader)
        val_loader = DataLoader(val_set, shuffle=False, generator=torch.Generator().manual_seed(seed + 1), **common_loader)
        model = build_model(config["model"]).to(device)
        if device.type == "cuda":
            model = model.to(memory_format=torch.channels_last)
        if config["optimizer"] == "sgd":
            optimizer = torch.optim.SGD(model.parameters(), lr=config["lr"], momentum=config["momentum"], weight_decay=config["weight_decay"])
        else:
            optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"])
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config["epochs"], eta_min=config["min_lr"])
        amp = bool(config["amp"] and device.type == "cuda")
        scaler = torch.amp.GradScaler("cuda", enabled=amp)
        criterion = nn.CrossEntropyLoss(label_smoothing=config["label_smoothing"])
        val_criterion = nn.CrossEntropyLoss()
        start_epoch, best_acc, best_loss, best_epoch = 1, -1.0, math.inf, 0
        metadata.update(split_signature=signature, train_samples=len(train_set), val_samples=len(val_set),
                        normalization_mean=mean.tolist(), normalization_std=std.tolist(),
                        parameters=count_parameters(model), model_config=model.model_config, amp_active=amp,
                        geometry_definition=geometry_definition(config["geometry_arm"]),
                        gaussian_augmentation=gaussian_definition(config["gaussian_rgb_std"]))
        if resume:
            # Trusted local checkpoints created by this project include NumPy/Python RNG state.
            saved = torch.load(resume, map_location="cpu", weights_only=False)
            previous = saved["metadata"]
            for key in ["config", "seed", "diagnostic", "synthetic", "limit_train", "limit_val", "split_signature", "source_sha256"]:
                if previous[key] != metadata[key]:
                    raise ValueError(f"Resume mismatch for {key}; create a separate run for changed experiments.")
            model.load_state_dict(saved["model"])
            optimizer.load_state_dict(saved["optimizer"])
            scheduler.load_state_dict(saved["scheduler"])
            scaler.load_state_dict(saved["scaler"])
            _restore_rng(saved["rng"], generator)
            start_epoch = saved["epoch"] + 1
            best_acc, best_loss, best_epoch = saved["best_accuracy"], saved["best_loss"], saved["best_epoch"]
            metadata["started_utc"] = previous["started_utc"]
            metadata["resumed_utc"] = utc_now()
            metadata.update(epoch=saved["epoch"], best_val_accuracy=best_acc,
                            best_val_loss=best_loss, best_epoch=best_epoch)
            if (directory / "STOP").exists():
                raise ValueError("Remove the run's STOP marker before explicitly resuming training.")
            resume_validated = True
            # A crash could occur after appending history but before writing last.pt.
            history_path = directory / "history.csv"
            with history_path.open(newline="", encoding="utf-8") as stream:
                rows = [row for row in csv.DictReader(stream) if int(row["epoch"]) < start_epoch]
            with history_path.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, HISTORY_FIELDS); writer.writeheader(); writer.writerows(rows)
        else:
            write_json(directory / "config.json", config)
            write_json(directory / "environment.json", environment_snapshot())
            np.savez_compressed(directory / "split.npz", train_indices=train_idx, val_indices=val_idx, mean=mean, std=std)
            snapshot = directory / "code_snapshot"
            snapshot.mkdir()
            for source in (PROJECT_ROOT / "cifar_lab").glob("*.py"):
                shutil.copy2(source, snapshot / source.name)
            with (directory / "history.csv").open("w", newline="", encoding="utf-8") as stream:
                csv.DictWriter(stream, HISTORY_FIELDS).writeheader()
        metadata["status"] = "running"
        write_json(directory / "run.json", metadata)
        logger.info("%s; parameters=%s; train=%s val=%s; epochs=%s; amp=%s", config["model"], metadata["parameters"], len(train_set), len(val_set), config["epochs"], amp)
        for epoch in range(start_epoch, config["epochs"] + 1):
            geometry_plan = train_set.set_geometry_epoch(seed, epoch)
            metadata["geometry_plan"] = geometry_plan
            tick = time.perf_counter()
            lr = optimizer.param_groups[0]["lr"]
            train_loss, train_acc, steps, skipped = _epoch(model, train_loader, device, criterion, optimizer, scaler, amp)
            val_loss, val_acc, _, _ = _epoch(model, val_loader, device, val_criterion, amp=amp)
            if device.type == "cuda":
                torch.cuda.synchronize()
            seconds = time.perf_counter() - tick
            scheduler.step()
            if val_acc > best_acc or (val_acc == best_acc and val_loss < best_loss):
                best_acc, best_loss, best_epoch = val_acc, val_loss, epoch
                save_checkpoint(directory / "best.pt", dict(model=model.state_dict(), epoch=epoch, val_accuracy=val_acc,
                                                            val_loss=val_loss, metadata=metadata))
            row = dict(epoch=epoch, train_loss=train_loss, train_accuracy=train_acc, val_loss=val_loss,
                       val_accuracy=val_acc, lr=lr, seconds=seconds, optimizer_steps=steps, skipped_amp_steps=skipped,
                       geometry_plan_sha256=geometry_plan["assignment_sha256"])
            with (directory / "history.csv").open("a", newline="", encoding="utf-8") as stream:
                csv.DictWriter(stream, HISTORY_FIELDS).writerow(row)
                stream.flush()
            save_checkpoint(directory / "last.pt", dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                scheduler=scheduler.state_dict(), scaler=scaler.state_dict(), rng=_rng_state(generator), epoch=epoch,
                best_accuracy=best_acc, best_loss=best_loss, best_epoch=best_epoch, metadata=metadata))
            metadata.update(epoch=epoch, best_val_accuracy=best_acc, best_val_loss=best_loss, best_epoch=best_epoch,
                            latest=row, updated_utc=utc_now())
            write_json(directory / "run.json", metadata)
            logger.info("epoch %3d/%d train_loss=%.4f train_acc=%.2f%% val_loss=%.4f val_acc=%.2f%% best=%.2f%% lr=%.6f time=%.1fs",
                        epoch, config["epochs"], train_loss, 100 * train_acc, val_loss, 100 * val_acc, 100 * best_acc, lr, seconds)
            if (directory / "STOP").exists():
                metadata["status"] = "stopped"
                logger.info("Graceful stop requested. last.pt can resume this exact experiment.")
                break
        else:
            metadata["status"] = "completed"
            metadata["completed_utc"] = utc_now()
        write_json(directory / "run.json", metadata)
        try:
            from .evaluation import plot_training_history
            plot_training_history(directory / "history.csv", directory)
        except Exception as exc:
            metadata["plot_error"] = str(exc)
            write_json(directory / "run.json", metadata)
            logger.exception("Weights are saved, but plotting failed; rerun the plot command after fixing the environment.")
        logger.info("Run %s: %s; best validation accuracy %.2f%% at epoch %d", directory.name, metadata["status"], 100 * best_acc, best_epoch)
        return directory
    except BaseException as exc:
        metadata.update(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                        error=repr(exc), updated_utc=utc_now())
        if resume_validated:
            write_json(directory / "run.json", metadata)
        else:
            write_json(directory / "resume_error.json", {"error": repr(exc), "updated_utc": utc_now()})
        logger.exception("Training did not complete")
        raise
    finally:
        for handler in logger.handlers[:]:
            handler.close(); logger.removeHandler(handler)
