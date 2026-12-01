"""Equal-area mask layouts on 12 frozen CIFAR-10 B/C/D/E models.

Install in scripts/ and run with an explicit frozen --manifest. All outputs,
including the pre-access protocol and completed prediction caches, are stored
under --output. A paused partial model is recomputed, completed models resume.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import os
from pathlib import Path
import statistics
import sys
import time

os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
os.environ.setdefault("MPLBACKEND", "Agg")
_root = Path(__file__).resolve().parents[1]
if not (_root / "cifar_lab").is_dir():
    _root = Path.cwd()
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))

import numpy as np
import torch

from cifar_lab.common import PROJECT_ROOT, read_json, utc_now, write_json
from cifar_lab.data import ARCHIVE_MD5, CLASS_NAMES, digest_file, load_arrays
from cifar_lab.models import build_model
from cifar_lab.study import _canonical_hash, _checkpoint, _device, _validated_manifest, _verify_data_binding
from cifar_lab.trainer import run_lock
from scripts.evaluate_input_robustness import _original_clean_anchor, _test_hash

SCHEMA = "cifar-lab-mask-geometry-v1"
N_IMAGES = 10_000
SEED = 20261123
REPEATS = 3
BATCH_SIZE = 128
BOOTSTRAP_DRAWS = 2000
VIEWS = ["clean"] + [f"square16_repeat{r}" for r in range(REPEATS)] \
    + [f"four8_repeat{r}" for r in range(REPEATS)]
LAYOUTS = ("square16", "four8")
CONTRASTS = (("D-B", "B", "D"), ("E-C", "C", "E"),
             ("C-B", "B", "C"), ("E-D", "D", "E"), ("E-B", "B", "E"))


def pause(marker):
    if marker is not None and marker.exists():
        raise InterruptedError(f"Mask geometry evaluation paused by {marker}")


def layouts(n=N_IMAGES):
    """Shared, balanced four-template assignment with matched pixel marginals."""
    square, four = [], []
    quadrants = np.asarray(((0, 0), (0, 16), (16, 0), (16, 16)), dtype=np.uint8)
    for repeat in range(REPEATS):
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([SEED, repeat])))
        template = np.arange(n, dtype=np.int64) % 4
        rng.shuffle(template)
        offset = np.stack((template // 2, template % 2), axis=1).astype(np.uint8)
        square.append(offset[:, None] * 16)
        four.append(offset[:, None] * 8 + quadrants)
    return {"square16": np.stack(square), "four8": np.stack(four)}


def layout_digest(coordinates):
    value = hashlib.sha256()
    for name in LAYOUTS:
        array = np.ascontiguousarray(coordinates[name])
        value.update(name.encode("ascii"))
        value.update(str((array.shape, array.dtype.str)).encode("ascii"))
        value.update(memoryview(array).cast("B"))
    return value.hexdigest()


def mask_tensor(coordinates, side):
    axis = torch.arange(32)
    positions = torch.as_tensor(coordinates.astype(np.int64))
    rows = axis[None, None, :] - positions[:, :, 0, None]
    columns = axis[None, None, :] - positions[:, :, 1, None]
    inside_y = (rows >= 0) & (rows < side)
    inside_x = (columns >= 0) & (columns < side)
    return (inside_y[:, :, :, None] & inside_x[:, :, None, :]).any(1)


def experiment_design(mask_sha):
    return {
        "schema": SCHEMA, "created_after_prior_clean_and_robustness_results": True,
        "question": "Does equal-area spatial mask layout change the observed Cutout/SE advantages?",
        "dataset": "complete official CIFAR-10 test_batch, original order, 1000 images per class",
        "archive_md5": ARCHIVE_MD5, "images": N_IMAGES, "batch_size": BATCH_SIZE,
        "groups": list("BCDE"), "training_seeds": [0, 1, 2], "perturbation_seed": SEED,
        "repeats": REPEATS, "view_order": VIEWS, "layout_content_sha256": mask_sha,
        "area_pixels": 256, "area_fraction": 0.25,
        "fill": "per-channel mean fitted on the original training partition, exactly zero after normalization",
        "square16": "Partition the image into a 4x4 grid of 8x8 cells. Shared template t in 0..3 picks "
                    "one 16x16 quadrant with top-left (16*(t//2),16*(t%2)).",
        "four8": "Shared template t picks four 8x8 cells with row indices (t//2,t//2+2) and "
                 "column indices (t%2,t%2+2) in the 4x4 grid. One per quadrant, with 8-pixel gaps and no overlap.",
        "position_matching": "Each of the four templates is used exactly 2500 times per repeat, randomly assigned to "
                             "images. Every pixel is masked exactly 25% of the time in each arm and each repeat. "
                             "Models share the assignment and both arms share each image's template number.",
        "rng": "PCG64 with SeedSequence([20261123,repeat]); shuffle arange(10000)%4 independently per repeat. "
               "All coordinates generated before image access, shared across models.",
        "precision": "FP32 parameters and inputs, no autocast, TF32 disabled, channels_last on CUDA",
        "primary_statistics": "Per-model dispersed minus contiguous accuracy, and D-B/E-C Cutout gains "
                              "under each layout and their difference. Positive layout difference favors four8.",
        "bootstrap": {"draws": BOOTSTRAP_DRAWS, "seed": SEED,
                      "method": "Percentile paired-image bootstrap, preserving all repeats and fixed training seeds "
                                "for each sampled image. Empirical-count multinomial draws are equivalent to index resampling."},
        "training_mask_context": "Training Cutout length16 uses boundary clipping, with an expected masked area about "
                                 "196/1024=19.14%; this evaluation fixes exactly 256/1024=25% for both arms.",
        "interpretation": "This grid comparison matches pixelwise marginal coverage and area but changes fragmentation "
                          "and joint spatial coverage. Results describe the four registered grid templates. "
                          "Image intervals are conditional on these fitted models and masks. Training-seed variation is shown "
                          "separately as sample SD over three seeds. Intervals are unadjusted for multiple comparisons.",
    }


def configure_runtime(device, threads):
    torch.set_num_threads(threads)
    if device.type == "cuda":
        torch.cuda.set_device(device)
        if hasattr(torch.backends, "fp32_precision"):
            torch.backends.fp32_precision = "ieee"
            torch.backends.cuda.matmul.fp32_precision = "ieee"
            torch.backends.cudnn.fp32_precision = "ieee"
        else:
            torch.set_float32_matmul_precision("highest")
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    return {"device": str(device), "torch": str(torch.__version__), "numpy": np.__version__,
            "cuda_build": torch.version.cuda, "threads": threads,
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "autocast": False, "tf32": False, "cudnn_benchmark": False,
            "memory_format": "channels_last" if device.type == "cuda" else "native"}


def frozen_entries(manifest):
    selected = [entry for entry in manifest["runs"] if entry["config"]["name"].split("_")[0] in set("BCDE")]
    actual = {(entry["config"]["name"].split("_")[0], entry["seed"]) for entry in selected}
    if len(selected) != 12 or actual != {(group, seed) for group in "BCDE" for seed in range(3)}:
        raise ValueError("This experiment requires exactly B/C/D/E at seeds 0,1,2.")
    for entry in selected:
        group = entry["config"]["name"].split("_")[0]
        expected_model = "se_resnet18" if group in "CE" else "resnet18"
        expected_cutout = 16 if group in "DE" else 0
        if entry["model"] != expected_model or entry["config"]["cutout_length"] != expected_cutout:
            raise ValueError(f"Unexpected B/C/D/E architecture or training Cutout: {entry['run_id']}")
    excluded = {"name", "model", "cutout_length", "data_root", "output_root"}
    common = [{key: value for key, value in entry["config"].items() if key not in excluded} for entry in selected]
    if any(config != common[0] for config in common[1:]):
        raise ValueError("Paired runs have unmatched base training conditions.")
    return sorted(selected, key=lambda entry: entry["run_id"])


def predict(entry, images, split, coordinates, device, marker):
    checkpoint = Path(entry["checkpoint_path"])
    if digest_file(checkpoint) != entry["checkpoint_sha256"]:
        raise ValueError(f"Checkpoint changed after preflight: {entry['run_id']}")
    model = build_model(entry["model"])
    model.load_state_dict(_checkpoint(checkpoint)["model"], strict=True)
    model = model.to(device=device, dtype=torch.float32).eval()
    if device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)
    mean = torch.as_tensor(split["mean"], dtype=torch.float32).reshape(1, 3, 1, 1)
    std = torch.as_tensor(split["std"], dtype=torch.float32).reshape(1, 3, 1, 1)
    predictions = np.empty((len(VIEWS), len(images)), dtype=np.uint8)
    with torch.inference_mode(), torch.autocast(device.type, enabled=False):
        for start in range(0, len(images), BATCH_SIZE):
            pause(marker)
            stop = min(start + BATCH_SIZE, len(images))
            tensor = torch.from_numpy(images[start:stop]).permute(0, 3, 1, 2).float().div_(255.0)
            normalized = (tensor - mean) / std
            for view in range(len(VIEWS)):
                inputs = normalized
                if view:
                    name = LAYOUTS[(view - 1) // REPEATS]
                    repeat = (view - 1) % REPEATS
                    side = 16 if name == "square16" else 8
                    mask = mask_tensor(coordinates[name][repeat, start:stop], side)
                    inputs = normalized.masked_fill(mask[:, None], 0.0)
                inputs = inputs.to(device)
                if device.type == "cuda":
                    inputs = inputs.contiguous(memory_format=torch.channels_last)
                predictions[view, start:stop] = model(inputs).argmax(1).cpu().numpy()
    del model
    return predictions


def bootstrap_stat(values, denominator, label):
    levels, counts = np.unique(values, return_counts=True)
    token = int(_canonical_hash(label)[:8], 16)
    rng = np.random.default_rng(np.random.SeedSequence([SEED, token]))
    samples = rng.multinomial(len(values), counts / len(values), size=BOOTSTRAP_DRAWS)
    ci = np.percentile(samples @ levels / (len(values) * denominator), [2.5, 97.5])
    return {"estimate": float(values.mean() / denominator), "ci95": ci.tolist()}


def seed_summary(values):
    return {"n": len(values), "mean": statistics.mean(values),
            "sample_std": statistics.stdev(values) if len(values) >= 2 else None,
            "values": values}


def summarize(completed, labels):
    runs, scores, entries = [], {}, {}
    for entry, predictions, info in completed:
        correct = predictions == labels[None]
        totals = np.stack((correct[0].astype(np.int16) * REPEATS,
                           correct[1:4].sum(0, dtype=np.int16), correct[4:7].sum(0, dtype=np.int16)))
        group = entry["config"]["name"].split("_")[0]
        scores[group, entry["seed"]] = totals
        entries[group, entry["seed"]] = entry
        accuracy = totals.mean(1) / REPEATS
        runs.append({"run_id": entry["run_id"], "group": group, "seed": entry["seed"],
                     "clean_accuracy": float(accuracy[0]), "square16_accuracy": float(accuracy[1]),
                     "four8_accuracy": float(accuracy[2]), "square16_drop": float(accuracy[0] - accuracy[1]),
                     "four8_drop": float(accuracy[0] - accuracy[2]),
                     "four8_minus_square16": bootstrap_stat(totals[2] - totals[1], REPEATS, entry["run_id"]),
                     "repeat_accuracies": {"square16": correct[1:4].mean(1).tolist(),
                                          "four8": correct[4:7].mean(1).tolist()},
                     "per_class": [{"class": name, "count": int(np.count_nonzero(labels == cls)),
                                    "square16_accuracy": float(totals[1, labels == cls].mean() / REPEATS),
                                    "four8_accuracy": float(totals[2, labels == cls].mean() / REPEATS)}
                                   for cls, name in enumerate(CLASS_NAMES)],
                     "cache": info})
    groups = []
    for group in "BCDE":
        members = [run for run in runs if run["group"] == group]
        if not members:
            continue
        seeds = sorted(run["seed"] for run in members)
        pooled = sum((scores[group, seed][2] - scores[group, seed][1]) for seed in seeds)
        groups.append({"group": group, "seeds": seeds,
                       **{key: seed_summary([run[key] for run in members]) for key in (
                           "clean_accuracy", "square16_accuracy", "four8_accuracy", "square16_drop", "four8_drop")},
                       "four8_minus_square16": seed_summary([run["four8_minus_square16"]["estimate"] for run in members]),
                       "fixed_seed_image_bootstrap": bootstrap_stat(pooled, REPEATS * len(seeds), ["group", group])})
    contrasts, aggregate_contrasts = [], []
    for label, reference, candidate in CONTRASTS:
        members, pooled = [], []
        for seed in range(3):
            if (reference, seed) not in scores or (candidate, seed) not in scores:
                continue
            difference = scores[candidate, seed] - scores[reference, seed]
            row = {"contrast": label, "seed": seed,
                   "reference_run": entries[reference, seed]["run_id"], "candidate_run": entries[candidate, seed]["run_id"],
                   "clean_gain": bootstrap_stat(difference[0], REPEATS, [label, seed, "clean"]),
                   "square16_gain": bootstrap_stat(difference[1], REPEATS, [label, seed, "square"]),
                   "four8_gain": bootstrap_stat(difference[2], REPEATS, [label, seed, "four"]),
                   "gain_change_four8_minus_square16": bootstrap_stat(difference[2] - difference[1], REPEATS, [label, seed, "change"])}
            members.append(row)
            pooled.append(difference)
            contrasts.append(row)
        if members:
            total = sum(pooled)
            aggregate_contrasts.append({
                "contrast": label, "seeds": [row["seed"] for row in members],
                **{key: seed_summary([row[key]["estimate"] for row in members]) for key in (
                    "clean_gain", "square16_gain", "four8_gain", "gain_change_four8_minus_square16")},
                "fixed_seed_image_bootstrap": bootstrap_stat(total[2] - total[1], REPEATS * len(members), [label, "pooled"])})
    return {"runs": runs, "groups": groups, "per_seed_contrasts": contrasts, "contrasts": aggregate_contrasts}


def write_csv(path, rows):
    if not rows:
        return
    temporary = path.with_suffix(".csv.tmp")
    with temporary.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def write_reports(output, result):
    write_json(output / "summary.json", result)
    rows = []
    for run in result["runs"]:
        row = {key: run[key] for key in ("run_id", "group", "seed", "clean_accuracy", "square16_accuracy",
                                        "four8_accuracy", "square16_drop", "four8_drop")}
        stat = run["four8_minus_square16"]
        rows.append({**row, "four8_minus_square16": stat["estimate"], "ci95_low": stat["ci95"][0], "ci95_high": stat["ci95"][1]})
    write_csv(output / "per_seed.csv", rows)
    rows = []
    for group in result["groups"]:
        row = {"group": group["group"], "seeds": ",".join(map(str, group["seeds"]))}
        for key in ("clean_accuracy", "square16_accuracy", "four8_accuracy", "square16_drop", "four8_drop", "four8_minus_square16"):
            row[key + "_mean"], row[key + "_sample_std"] = group[key]["mean"], group[key]["sample_std"]
        rows.append(row)
    write_csv(output / "group_summary.csv", rows)
    rows = []
    for contrast in result["per_seed_contrasts"]:
        row = {key: contrast[key] for key in ("contrast", "seed", "reference_run", "candidate_run")}
        for key in ("clean_gain", "square16_gain", "four8_gain", "gain_change_four8_minus_square16"):
            row[key] = contrast[key]["estimate"]
            row[key + "_ci95_low"], row[key + "_ci95_high"] = contrast[key]["ci95"]
        rows.append(row)
    write_csv(output / "contrasts.csv", rows)
    def fmt(stat):
        text = f"{stat['mean'] * 100:.2f}"
        return text if stat["sample_std"] is None else text + f" ± {stat['sample_std'] * 100:.2f}"
    lines = ["# Equal-area mask geometry", "",
             f"Completed {len(result['runs'])}/12 frozen models. Manifest SHA-256 {result['manifest_sha256']}.",
             "Each mask removes exactly 256/1024 pixels with training-mean fill. Three pre-generated shared masks per image.",
             "Accuracy and differences below use percent and percentage points, respectively. ± is sample SD across training seeds.", "",
             "| Group | Seeds | Clean % | Square16 % | Four8 % | Four8 minus square16 pp |",
             "|---|---|---:|---:|---:|---:|"]
    for group in result["groups"]:
        lines.append("| " + " | ".join([group["group"], ",".join(map(str, group["seeds"]))]
                     + [fmt(group[key]) for key in ("clean_accuracy", "square16_accuracy", "four8_accuracy", "four8_minus_square16")]) + " |")
    lines += ["", "| Model contrast | Square16 gain pp | Four8 gain pp | Change of gain pp |",
              "|---|---:|---:|---:|"]
    for contrast in result["contrasts"]:
        lines.append("| " + " | ".join([contrast["contrast"]] + [fmt(contrast[key]) for key in (
            "square16_gain", "four8_gain", "gain_change_four8_minus_square16")]) + " |")
    lines += ["", "Each arm masks exactly 25% of pixels. The four shared grid templates are randomly assigned to exactly "
              "2500 images each per repeat, so every pixel has exactly 25% empirical coverage in each arm. "
              "The comparison changes fragmentation and joint spatial coverage on this grid.",
              "Training Cutout16 clips at the boundaries and has approximately 19.14% expected coverage. "
              "Both evaluation layouts use the fixed 25% area.",
              "Image bootstrap intervals preserve repeats and fixed seeds per image. They condition on these fitted models "
              "and sampled masks, and have no multiple-comparison adjustment. The reused official test images have informed "
              "earlier experiments, so this is a registered follow-up to those results.", ""]
    temporary = output / "summary.md.tmp"
    temporary.write_text("\n".join(lines), encoding="utf-8")
    temporary.replace(output / "summary.md")


def plot_outputs(output, result, images, split, coordinates):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.2), constrained_layout=True)
    for group in result["groups"]:
        for key, color in (("square16_accuracy", "#4c78a8"), ("four8_accuracy", "#e88336")):
            x = "BCDE".index(group["group"]) + (-0.16 if key.startswith("square") else 0.16)
            axes[0].bar(x, group[key]["mean"] * 100, width=0.3, color=color,
                        yerr=group[key]["sample_std"] * 100 if group[key]["sample_std"] is not None else None,
                        capsize=3)
        stat = group["fixed_seed_image_bootstrap"]
        point = stat["estimate"] * 100
        low, high = np.asarray(stat["ci95"]) * 100
        axes[1].errorbar(point, group["group"], xerr=[[max(0, point - low)], [max(0, high - point)]], fmt="o", color="#335f72")
    from matplotlib.patches import Patch
    axes[0].legend(handles=[Patch(color="#4c78a8", label="One 16x16"), Patch(color="#e88336", label="Four 8x8")])
    axes[0].set(xticks=range(4), xticklabels=list("BCDE"), ylim=(0, 100), ylabel="Accuracy (%)",
                title="Mean across seeds; sample SD")
    axes[1].axvline(0, color="gray", linestyle="--", linewidth=1)
    axes[1].set(xlabel="Four8 minus square16 (percentage points)",
                title="Fixed-seed mean; paired-image 95% interval")
    fig.savefig(output / "mask_geometry.png", dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(3, 3, figsize=(7, 7), constrained_layout=True)
    for row in range(3):
        raw = images[row].astype(np.float32) / 255
        axes[row, 0].imshow(raw)
        for column, name in enumerate(LAYOUTS, start=1):
            side = 16 if name == "square16" else 8
            mask = mask_tensor(coordinates[name][0, row:row + 1], side)[0].numpy()
            altered = raw.copy()
            altered[mask] = split["mean"]
            axes[row, column].imshow(altered)
        for axis in axes[row]:
            axis.axis("off")
    for axis, title in zip(axes[0], ("Original", "One 16x16", "Four 8x8")):
        axis.set_title(title)
    fig.suptitle("Official image indices 0, 1, 2; fixed repeat 0")
    fig.savefig(output / "mask_examples.png", dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.5), constrained_layout=True)
    for axis, name in zip(axes, LAYOUTS):
        side = 16 if name == "square16" else 8
        coverage = mask_tensor(coordinates[name][0], side).float().mean(0).numpy()
        plot = axis.imshow(coverage, vmin=0, vmax=0.5, cmap="viridis")
        axis.set_title(f"{name}: mean coverage {coverage.mean():.2%}")
        axis.set(xlabel="Pixel column", ylabel="Pixel row")
    fig.colorbar(plot, ax=axes, label="Masked frequency, repeat 0")
    fig.savefig(output / "pixel_coverage.png", dpi=180)
    plt.close(fig)


def evaluate(manifest_path, output, device="auto", pause_path=None, threads=4):
    marker = Path(pause_path).resolve() if pause_path else None
    pause(marker)
    torch.set_num_threads(threads)
    manifest_path, manifest, manifest_sha = _validated_manifest(manifest_path)
    entries = frozen_entries(manifest)
    output = Path(output).resolve()
    if any(output == Path(entry["run_dir"]).resolve() or Path(entry["run_dir"]).resolve() in output.parents
           for entry in manifest["runs"]):
        raise ValueError("Use an output directory outside every frozen run.")
    if output.drive.upper() != PROJECT_ROOT.drive.upper():
        raise ValueError("Run from the intended project drive and write outputs on that same drive.")
    root_paths = {(PROJECT_ROOT / entry["config"]["data_root"]).resolve() for entry in entries}
    if len(root_paths) != 1 or len({entry["config"]["split_seed"] for entry in entries}) != 1:
        raise ValueError("The paired study requires a shared official data root and split seed.")
    root = next(iter(root_paths))
    if not (root / "cifar-10-python.tar.gz").is_file():
        raise FileNotFoundError("Place the already verified official archive in the project data directory.")
    device = _device(device)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    runtime = configure_runtime(device, threads)
    coordinates = layouts()
    design = experiment_design(layout_digest(coordinates))
    code_paths = [Path(__file__), PROJECT_ROOT / "scripts/evaluate_input_robustness.py"]
    code_paths += [PROJECT_ROOT / "cifar_lab" / name for name in ("data.py", "models.py", "study.py")]
    code_hashes = {path.name: digest_file(path) for path in code_paths}
    registration = {"manifest_path": str(manifest_path), "manifest_sha256": manifest_sha,
                    "runtime": runtime, "source_sha256": code_hashes, **design}
    identity = _canonical_hash(registration)
    output.mkdir(parents=True, exist_ok=True)
    with run_lock(output):
        protocol = output / "protocol.json"
        if protocol.exists():
            previous = read_json(protocol)
            if previous.get("identity") != identity or _canonical_hash(previous["registration"]) != identity:
                raise ValueError("Output belongs to a different registered experiment. Choose a separate output path.")
        else:
            write_json(protocol, {"registered_utc": utc_now(), "identity": identity, "registration": registration})
        pause(marker)
        layout_file = output / "mask_layouts.npz"
        if layout_file.exists():
            with np.load(layout_file, allow_pickle=False) as saved:
                if layout_digest({name: saved[name] for name in LAYOUTS}) != design["layout_content_sha256"]:
                    raise ValueError("Saved mask coordinates have changed.")
        else:
            with layout_file.with_suffix(".npz.tmp").open("wb") as stream:
                np.savez_compressed(stream, **coordinates)
            layout_file.with_suffix(".npz.tmp").replace(layout_file)
        pause(marker)
        train_images, train_labels, images, labels = load_arrays(root, synthetic=False, include_test=True)
        if (images is None or images.shape != (N_IMAGES, 32, 32, 3) or images.dtype != np.uint8
                or labels is None or labels.shape != (N_IMAGES,) or labels.dtype.kind not in "iu"
                or not np.array_equal(np.bincount(labels, minlength=10), np.repeat(1000, 10))):
            raise ValueError("Official test arrays do not have the expected size/class counts.")
        entry = entries[0]
        split = _verify_data_binding(entry, read_json(Path(entry["run_dir"]) / "run.json"),
                                     train_images, train_labels, root)
        del train_images, train_labels
        binding = {"identity": identity, "test_sha256": _test_hash(images, labels),
                   "mask_file_sha256": digest_file(layout_file), "split_content_sha256": entry["split_content_sha256"],
                   "normalization_mean": split["mean"].tolist(), "normalization_std": split["std"].tolist(),
                   "per_pixel_mask_frequency": {name: {"minimum": 0.25, "maximum": 0.25, "mean": 0.25}
                                               for name in LAYOUTS}}
        binding_path = output / "dataset_binding.json"
        if binding_path.exists() and read_json(binding_path) != binding:
            raise ValueError("Dataset or mask binding changed.")
        write_json(binding_path, binding)
        prediction_dir = output / "predictions"
        prediction_dir.mkdir(exist_ok=True)
        completed = []
        for entry in entries:
            pause(marker)
            path = prediction_dir / (entry["run_id"] + ".npz")
            metadata_path = path.with_suffix(".json")
            expected = {"run_id": entry["run_id"], "checkpoint_sha256": entry["checkpoint_sha256"], **binding}
            if metadata_path.exists():
                info = read_json(metadata_path)
                if (info.get("binding") != expected or not path.is_file()
                        or info.get("predictions_sha256") != digest_file(path)):
                    raise ValueError(f"Prediction cache identity/hash mismatch: {path}")
                with np.load(path, allow_pickle=False) as saved:
                    predictions = saved["y_pred"]
                    if (not np.array_equal(saved["y_true"], labels)
                            or not np.array_equal(saved["image_indices"], np.arange(N_IMAGES))
                            or not np.array_equal(saved["view_names"], VIEWS)):
                        raise ValueError(f"Prediction cache labels/order mismatch: {path}")
                print(f"Reused {entry['run_id']}", flush=True)
            else:
                print(f"Evaluating {entry['run_id']}: 7 views x 10000 official images", flush=True)
                start = time.perf_counter()
                predictions = predict(entry, images, split, coordinates, device, marker)
                with path.with_suffix(".npz.tmp").open("wb") as stream:
                    np.savez_compressed(stream, y_pred=predictions, y_true=labels,
                                        image_indices=np.arange(N_IMAGES), view_names=np.asarray(VIEWS))
                path.with_suffix(".npz.tmp").replace(path)
                info = {"binding": expected, "predictions_sha256": digest_file(path),
                        "seconds": time.perf_counter() - start, "completed_utc": utc_now(),
                        "prior_clean_anchor": _original_clean_anchor(entry, labels, predictions[0])}
                write_json(metadata_path, info)
            if predictions.dtype != np.uint8 or predictions.shape != (7, N_IMAGES) or np.any(predictions >= 10):
                raise ValueError(f"Invalid prediction cache values: {path}")
            completed.append((entry, predictions, info))
            result = {"manifest_sha256": manifest_sha, **binding, "expected_runs": 12,
                      "completed_runs": len(completed), "missing_runs": [e["run_id"] for e in entries[len(completed):]],
                      **summarize(completed, labels)}
            write_reports(output, result)
            run = result["runs"][-1]
            print(f"  clean {100*run['clean_accuracy']:.2f}%; square16 {100*run['square16_accuracy']:.2f}%; "
                  f"four8 {100*run['four8_accuracy']:.2f}%; difference {100*run['four8_minus_square16']['estimate']:+.2f} pp", flush=True)
        plot_outputs(output, result, images, split, coordinates)
        artifacts = [path for path in output.iterdir() if path.is_file() and path.name not in {".training.lock", "evaluation_complete.json"}]
        hashes = {path.name: digest_file(path) for path in artifacts}
        hashes.update({str(path.relative_to(output)): digest_file(path) for path in prediction_dir.iterdir() if path.is_file()})
        write_json(output / "evaluation_complete.json", {"identity": identity, "completed_utc": utc_now(),
                                                        "models": 12, "artifact_sha256": hashes})
    return result


def self_test():
    torch.set_num_threads(2)
    coordinates = layouts(20)
    assert layout_digest(coordinates) == layout_digest(layouts(20))
    for repeat in range(REPEATS):
        for name, side in (("square16", 16), ("four8", 8)):
            masked = mask_tensor(coordinates[name][repeat], side)
            assert masked.shape == (20, 32, 32)
            assert bool(torch.all(masked.sum((1, 2)) == 256))
            assert bool(torch.all(masked.sum(0) == 5))
        blocks = coordinates["four8"][repeat].astype(np.int64)
        assert np.all(blocks[:, 2:, 0].min(1) - (blocks[:, :2, 0] + 8).max(1) == 8)
        assert np.all(blocks[:, [1, 3], 1].min(1) - (blocks[:, [0, 2], 1] + 8).max(1) == 8)
    for side in (8, 16):
        edge = np.array([[[0, 0]], [[32 - side, 32 - side]]], dtype=np.uint8)
        assert bool(torch.all(mask_tensor(edge, side).sum((1, 2)) == side * side))
    stats = bootstrap_stat(np.array([-3, -3, -3]), 3, "constant")
    assert stats == {"estimate": -1.0, "ci95": [-1.0, -1.0]}
    print("CPU self-test passed: deterministic coordinates, exact area, bounds, gap, and paired statistic.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "reports/supplementary/mask_geometry")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--pause-path", type=Path)
    parser.add_argument("--threads", type=int, default=4, choices=range(1, 33))
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return 0
    if args.manifest is None:
        parser.error("--manifest is required for the real evaluation.")
    try:
        result = evaluate(args.manifest, args.output, args.device, args.pause_path, args.threads)
    except InterruptedError as exc:
        print(exc, flush=True)
        return 130
    print(f"Finished {result['completed_runs']}/12 frozen models. Results: {args.output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
