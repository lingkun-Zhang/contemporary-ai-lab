from __future__ import annotations

import math
import numbers
import re

from .common import read_json

DEFAULTS = dict(
    name="experiment", model="resnet18", epochs=100, batch_size=128,
    lr=0.1, momentum=0.9, weight_decay=0.0005, optimizer="sgd",
    label_smoothing=0.0, min_lr=0.0, augment=True, cutout_length=0,
    split_seed=42, workers=0, amp=True, deterministic=True,
    data_root="data", output_root="runs", threads=4, geometry_arm="none", gaussian_rgb_std=0.0,
)


def load_config(path, overrides=None):
    supplied = read_json(path)
    if not isinstance(supplied, dict):
        raise ValueError("The experiment configuration must be a JSON object.")
    unknown = set(supplied) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"Unknown config keys: {sorted(unknown)}")
    config = {**DEFAULTS, **supplied}
    if overrides:
        unknown = set(overrides) - set(DEFAULTS)
        if unknown:
            raise ValueError(f"Unknown override keys: {sorted(unknown)}")
        config.update({k: v for k, v in overrides.items() if v is not None})
    if not isinstance(config["name"], str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", config["name"]):
        raise ValueError("Experiment name must use letters, digits, underscores, or hyphens, and start with a letter or digit.")
    if config["model"] not in {"tinycnn", "resnet18", "se_resnet18"}:
        raise ValueError("Unknown model.")

    if not isinstance(config["geometry_arm"], str) or config["geometry_arm"] not in {"none", "square16", "four8"}:
        raise ValueError("geometry_arm must be none, square16, or four8.")
    if config["workers"] != 0 or config["cutout_length"] != 0:
        raise ValueError("Geometry study requires workers=0 and original cutout_length=0.")
    for key in ["epochs", "batch_size", "threads", "workers", "cutout_length", "split_seed"]:
        value = config[key]
        if isinstance(value, bool) or not isinstance(value, numbers.Integral):
            raise ValueError(f"{key} must be an integer.")
        minimum = 1 if key in {"epochs", "batch_size", "threads"} else 0
        if value < minimum:
            raise ValueError(f"{key} must be at least {minimum}.")
    if config["split_seed"] > 2**32 - 1:
        raise ValueError("split_seed must be between 0 and 2**32-1.")
    for key in ["lr", "min_lr", "momentum", "weight_decay", "label_smoothing", "gaussian_rgb_std"]:
        value = config[key]
        if isinstance(value, bool) or not isinstance(value, numbers.Real) or not math.isfinite(value):
            raise ValueError(f"{key} must be a finite number.")
    if not 0 <= config["gaussian_rgb_std"] <= 1:
        raise ValueError("gaussian_rgb_std must be within [0, 1].")
    for key in ["augment", "amp", "deterministic"]:
        if not isinstance(config[key], bool):
            raise ValueError(f"{key} must be a boolean.")
    for key in ["data_root", "output_root"]:
        if not isinstance(config[key], str) or not config[key].strip():
            raise ValueError(f"{key} must be a nonempty path string.")
    if not 0 < config["lr"] or config["min_lr"] < 0 or config["min_lr"] > config["lr"]:
        raise ValueError("Invalid worker count or learning-rate range.")
    if not 0 <= config["momentum"] < 1 or config["weight_decay"] < 0:
        raise ValueError("Momentum must be in [0,1), and weight decay must be nonnegative.")
    if not 0 <= config["cutout_length"] <= 32 or not 0 <= config["label_smoothing"] < 1:
        raise ValueError("Invalid Cutout length or label smoothing.")
    if config["optimizer"] not in {"sgd", "adamw"}:
        raise ValueError("Optimizer must be sgd or adamw.")
    return config
