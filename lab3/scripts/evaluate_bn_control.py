"""Train-only BatchNorm refresh control for the registered mask-geometry study.

Install in scripts/. The original three fixed test views are recovered from
verified geometry artifacts. Each fresh BN branch is independently initialized
from the same original checkpoint. No learned parameter is optimized.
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
from torch import nn

from cifar_lab.common import PROJECT_ROOT, read_json, utc_now, write_json
from cifar_lab.data import CLASS_NAMES, digest_file, load_arrays
from cifar_lab.models import build_model
from cifar_lab.study import _canonical_hash, _checkpoint, _device, _validated_manifest, _verify_data_binding
from scripts import evaluate_mask_geometry as geometry

SCHEMA = "cifar-lab-train-only-bn-control-v1"
SEED = 20261127
PER_CLASS = 384
CALIBRATION_IMAGES = 3840
BATCH_SIZE = 128
TEST_IMAGES = 10_000
BRANCHES = ("clean", "square16", "four8")
TEST_VIEWS = BRANCHES
ORIGINAL_ROWS = (0, 1, 4)
BOOTSTRAP_DRAWS = 2000
CITATION = "https://proceedings.neurips.cc/paper_files/paper/2020/hash/85690f81aadc1749175c187784afc9ee-Abstract.html"


def array_digest(arrays):
    result = hashlib.sha256()
    for name, value in sorted(arrays.items()):
        array = np.ascontiguousarray(value)
        result.update(name.encode("utf-8"))
        result.update(str((array.shape, array.dtype.str)).encode("ascii"))
        result.update(memoryview(array).cast("B"))
    return result.hexdigest()


def save_arrays(path, arrays):
    temporary = path.with_suffix(".npz.tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    temporary.replace(path)


def calibration_plan(labels, split):
    """Select from the saved training partition, then share one shuffled order."""
    chosen, templates = [], []
    train = np.asarray(split["train_indices"])
    for cls in range(10):
        candidates = np.sort(train[labels[train] == cls])
        if len(candidates) < PER_CLASS:
            raise ValueError("The saved training partition has insufficient class support.")
        rng = np.random.default_rng(np.random.SeedSequence([SEED, 1, cls]))
        chosen.append(rng.choice(candidates, PER_CLASS, replace=False))
        template = np.arange(PER_CLASS, dtype=np.uint8) % 4
        np.random.default_rng(np.random.SeedSequence([SEED, 2, cls])).shuffle(template)
        templates.append(template)
    indices, templates = np.concatenate(chosen), np.concatenate(templates)
    order = np.random.default_rng(np.random.SeedSequence([SEED, 3])).permutation(len(indices))
    indices, templates = indices[order], templates[order]
    if (len(np.unique(indices)) != CALIBRATION_IMAGES or np.intersect1d(indices, split["val_indices"]).size
            or not np.isin(indices, train).all() or len(indices) % BATCH_SIZE):
        raise ValueError("Calibration identities fail the train-only, unique, full-batch requirements.")
    offsets = np.stack((templates // 2, templates % 2), axis=1)
    quadrants = np.asarray(((0, 0), (0, 16), (16, 0), (16, 16)), dtype=np.uint8)
    return {"train_indices_in_batch_order": indices.astype(np.int64), "template_ids": templates,
            "labels_for_stratification_only": labels[indices],
            "square16": offsets[:, None] * 16, "four8": offsets[:, None] * 8 + quadrants}


def geometry_header(folder, manifest_sha, entries):
    protocol = read_json(folder / "protocol.json")
    complete = read_json(folder / "evaluation_complete.json")
    binding = read_json(folder / "dataset_binding.json")
    registration = protocol["registration"]
    if (registration["schema"] != geometry.SCHEMA or registration["manifest_sha256"] != manifest_sha
            or _canonical_hash(registration) != protocol["identity"]
            or complete.get("identity") != protocol["identity"] or complete.get("models") != 12
            or binding["identity"] != protocol["identity"]):
        raise ValueError("Geometry outputs do not bind this completed frozen 12-model study.")
    # Require all original artifacts to be complete and unmodified.
    hashes = complete.get("artifact_sha256", {})
    required = {"protocol.json", "mask_layouts.npz", "dataset_binding.json", "summary.json"}
    for entry in entries:
        required.update(f"predictions/{entry['run_id']}{suffix}" for suffix in (".npz", ".json"))
    paths = {Path(name.replace("\\", "/")).as_posix(): sha for name, sha in hashes.items()}
    if not required.issubset(paths):
        raise ValueError("Geometry completion marker is missing required prediction artifacts.")
    for name, sha in paths.items():
        candidate = (folder / name).resolve()
        if folder not in candidate.parents or not candidate.is_file() or digest_file(candidate) != sha:
            raise ValueError(f"Geometry artifact failed hash/path verification: {name}")
    if binding["mask_file_sha256"] != paths["mask_layouts.npz"]:
        raise ValueError("Geometry mask archive and dataset binding disagree.")
    helper_sha = digest_file(PROJECT_ROOT / "scripts/evaluate_mask_geometry.py")
    if registration["source_sha256"].get("evaluate_mask_geometry.py") != helper_sha:
        raise ValueError("The mask helper changed since the original geometry protocol.")
    return {"protocol": protocol, "binding": binding, "artifact_sha256": paths,
            "complete_sha256": digest_file(folder / "evaluation_complete.json")}


def recover_original(folder, header, entry, labels):
    path = folder / "predictions" / f"{entry['run_id']}.npz"
    metadata = read_json(path.with_suffix(".json"))
    expected = {"run_id": entry["run_id"], "checkpoint_sha256": entry["checkpoint_sha256"], **header["binding"]}
    if metadata["binding"] != expected or metadata["predictions_sha256"] != digest_file(path):
        raise ValueError("An original geometry prediction cache has changed identity.")
    with np.load(path, allow_pickle=False) as saved:
        if (not np.array_equal(saved["y_true"], labels)
                or not np.array_equal(saved["image_indices"], np.arange(TEST_IMAGES))
                or not np.array_equal(saved["view_names"], geometry.VIEWS)):
            raise ValueError("Geometry baseline test views or image order disagree.")
        predictions = saved["y_pred"]
        if predictions.dtype != np.uint8 or predictions.shape != (7, TEST_IMAGES) or np.any(predictions >= 10):
            raise ValueError("Invalid original geometry prediction values.")
        return predictions[list(ORIGINAL_ROWS)].copy()


def tensor_hash(state):
    return array_digest({name: value.detach().cpu().contiguous().numpy() for name, value in state.items()})


def bn_keys(model):
    names = []
    for name, module in model.named_modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            if not module.track_running_stats:
                raise ValueError("BatchNorm must track its running statistics.")
            prefix = name + "." if name else ""
            names.extend(prefix + suffix for suffix in ("running_mean", "running_var", "num_batches_tracked"))
    if not names:
        raise ValueError("This control requires BatchNorm layers.")
    return set(names)


def recalibrate(model, original_state, batches):
    """Average batch means and unbiased within-batch variances cumulatively."""
    model.load_state_dict(original_state, strict=True)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    allowed = bn_keys(model)
    layers = [module for module in model.modules() if isinstance(module, nn.modules.batchnorm._BatchNorm)]
    for module in layers:
        module.reset_running_stats()
        module.momentum = None
        module.train()
    count = 0
    with torch.no_grad():
        for inputs in batches:
            with torch.autocast(inputs.device.type, enabled=False):
                model(inputs)
            count += 1
    model.eval()
    state = model.state_dict()
    changed = []
    for name, value in state.items():
        if not torch.equal(value.detach().cpu(), original_state[name].detach().cpu()):
            changed.append(name)
            if name not in allowed:
                raise RuntimeError(f"Recalibration changed a learned parameter/non-BN buffer: {name}")
    if any(parameter.requires_grad for parameter in model.parameters()):
        raise RuntimeError("A learned parameter was not frozen.")
    for name in allowed:
        value = state[name]
        if not torch.isfinite(value).all() or (name.endswith("running_var") and torch.any(value < 0)):
            raise RuntimeError(f"Invalid refreshed BN buffer: {name}")
        if name.endswith("num_batches_tracked") and int(value.item()) != count:
            raise RuntimeError("BN batch counter does not match the complete calibration pass.")
    fixed = {name: value for name, value in state.items() if name not in allowed}
    expected_fixed = {name: value for name, value in original_state.items() if name not in allowed}
    before_sha, after_sha = tensor_hash(expected_fixed), tensor_hash(fixed)
    if before_sha != after_sha:
        raise RuntimeError("The frozen learned parameters or non-BN buffers changed.")
    buffers = {name: state[name].detach().cpu().clone() for name in sorted(allowed)}
    audit = {"batches": count, "bn_layers": len(layers), "only_bn_buffers_changed": True,
             "frozen_state_before_sha256": before_sha, "frozen_state_after_sha256": after_sha,
             "bn_buffer_sha256": tensor_hash(buffers), "changed_buffers": sorted(changed)}
    return buffers, audit


def normalized_batches(images, indices, split, branch, coordinates, device, marker):
    mean = torch.as_tensor(split["mean"], dtype=torch.float32).reshape(1, 3, 1, 1)
    std = torch.as_tensor(split["std"], dtype=torch.float32).reshape(1, 3, 1, 1)
    for start in range(0, len(indices), BATCH_SIZE):
        geometry.pause(marker)
        stop = min(start + BATCH_SIZE, len(indices))
        tensor = torch.from_numpy(images[indices[start:stop]]).permute(0, 3, 1, 2).float().div_(255.0)
        tensor = (tensor - mean) / std
        if branch != "clean":
            side = 16 if branch == "square16" else 8
            mask = geometry.mask_tensor(coordinates[branch][start:stop], side)
            tensor = tensor.masked_fill(mask[:, None], 0.0)
        tensor = tensor.to(device)
        if device.type == "cuda":
            tensor = tensor.contiguous(memory_format=torch.channels_last)
        yield tensor


def evaluate_branch(entry, branch, train_images, test_images, split, plan, masks, device, marker):
    checkpoint = Path(entry["checkpoint_path"])
    if digest_file(checkpoint) != entry["checkpoint_sha256"]:
        raise ValueError(f"Original checkpoint changed: {entry['run_id']}")
    original = _checkpoint(checkpoint)["model"]
    model = build_model(entry["model"]).to(device=device, dtype=torch.float32)
    if device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)
    batches = normalized_batches(train_images, plan["train_indices_in_batch_order"], split, branch, plan, device, marker)
    buffers, audit = recalibrate(model, original, batches)
    if audit["batches"] != CALIBRATION_IMAGES // BATCH_SIZE:
        raise RuntimeError("Calibration did not consume exactly 30 complete batches.")
    predictions = np.empty((3, len(test_images)), dtype=np.uint8)
    with torch.no_grad(), torch.autocast(device.type, enabled=False):
        for view, name in enumerate(TEST_VIEWS):
            batches = normalized_batches(test_images, np.arange(len(test_images)), split, name, masks, device, marker)
            start = 0
            for tensor in batches:
                stop = start + len(tensor)
                predictions[view, start:stop] = model(tensor).argmax(1).cpu().numpy()
                start = stop
    after = {name: model.state_dict()[name] for name in buffers}
    if tensor_hash(after) != audit["bn_buffer_sha256"]:
        raise RuntimeError("BN buffers changed during held-out test inference.")
    del model
    return predictions, buffers, audit


def statistic(scores, label):
    values, counts = np.unique(scores, return_counts=True)
    seed = int(_canonical_hash(label)[:8], 16)
    rng = np.random.default_rng(np.random.SeedSequence([SEED, seed]))
    draws = rng.multinomial(len(scores), counts / len(scores), size=BOOTSTRAP_DRAWS)
    lower, upper = np.quantile(draws @ values / len(scores), [.025, .975])
    return {"estimate": float(scores.mean()), "ci95": [float(lower), float(upper)]}


def model_effects(correct):
    """Each value is a per-image paired score, in accuracy units."""
    effects = {}
    for branch in ("original", *BRANCHES):
        if branch in correct:
            effects[f"geometry_gap__{branch}"] = correct[branch][2] - correct[branch][1]
    if "clean" in correct and "four8" in correct:
        effects["four8_test_recovery__four8_vs_clean_refresh"] = correct["four8"][2] - correct["clean"][2]
    if "original" in correct and "four8" in correct:
        effects["four8_test_recovery__four8_vs_original"] = correct["four8"][2] - correct["original"][2]
    if "clean" in correct and "square16" in correct:
        effects["square16_test_recovery__square_vs_clean_refresh"] = correct["square16"][1] - correct["clean"][1]
    if "square16" in correct and "four8" in correct:
        effects["geometry_gap__matched_refresh"] = correct["four8"][2] - correct["square16"][1]
    if all(branch in correct for branch in BRANCHES):
        effects["geometry_gap_change__matched_vs_clean_refresh"] = (
            correct["four8"][2] - correct["square16"][1] - correct["clean"][2] + correct["clean"][1])
    return effects


def summarize(entries, originals, calibrated, labels):
    accuracy, effects, per_image, correctness = [], [], {}, {}
    for entry in entries:
        run_id = entry["run_id"]
        group = entry["config"]["name"].split("_")[0]
        available = {"original": originals[run_id]}
        available.update({branch: calibrated[run_id, branch] for branch in BRANCHES if (run_id, branch) in calibrated})
        correct = {branch: (prediction == labels[None]).astype(np.int16) for branch, prediction in available.items()}
        correctness[group, entry["seed"]] = correct
        for branch, scores in correct.items():
            for view, name in enumerate(TEST_VIEWS):
                accuracy.append({"run_id": run_id, "group": group, "seed": entry["seed"], "branch": branch,
                                 "view": name, "accuracy": float(scores[view].mean())})
        for name, scores in model_effects(correct).items():
            key = ("model", group, name)
            per_image.setdefault(key, []).append(scores)
            effects.append({"family": "model", "target": group, "effect": name, "seed": entry["seed"],
                            **statistic(scores, [run_id, name])})
    for label, reference, candidate in (("D-B", "B", "D"), ("E-C", "C", "E"), ("C-B", "B", "C"), ("E-D", "D", "E")):
        for seed in range(3):
            before, after = correctness[reference, seed], correctness[candidate, seed]
            deltas = {branch: after[branch] - before[branch] for branch in before.keys() & after.keys()}
            scores_by_name = {}
            for branch, value in deltas.items():
                for view, name in enumerate(TEST_VIEWS):
                    scores_by_name[f"gain__{branch}__{name}"] = value[view]
            if "clean" in deltas and "four8" in deltas:
                scores_by_name["four8_gain_change__four8_vs_clean_refresh"] = deltas["four8"][2] - deltas["clean"][2]
            if "clean" in deltas and "square16" in deltas:
                scores_by_name["square16_gain_change__square_vs_clean_refresh"] = deltas["square16"][1] - deltas["clean"][1]
            for name, scores in scores_by_name.items():
                per_image.setdefault(("contrast", label, name), []).append(scores)
                effects.append({"family": "contrast", "target": label, "effect": name, "seed": seed,
                                **statistic(scores, [label, seed, name])})
    aggregated = []
    for key, vectors in per_image.items():
        family, target, name = key
        members = [row for row in effects if (row["family"], row["target"], row["effect"]) == key]
        values = [row["estimate"] for row in members]
        pooled = sum(vectors) / len(vectors)
        aggregated.append({"family": family, "target": target, "effect": name, "n_seeds": len(values),
                           "seeds": [row["seed"] for row in members], "mean": statistics.mean(values),
                           "sample_std": statistics.stdev(values) if len(values) > 1 else None,
                           "values": values, "fixed_seed_image_bootstrap": statistic(pooled, [*key, "fixed_seed_average"])})
    return {"accuracy": accuracy, "per_seed_effects": effects, "effects": aggregated}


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
    write_csv(output / "accuracy.csv", result["accuracy"])
    write_csv(output / "per_seed_effects.csv", [
        {key: row[key] for key in ("family", "target", "effect", "seed", "estimate")} |
        {"ci95_low": row["ci95"][0], "ci95_high": row["ci95"][1]} for row in result["per_seed_effects"]])
    write_csv(output / "effects.csv", [
        {key: row[key] for key in ("family", "target", "effect", "n_seeds", "mean", "sample_std")} |
        {"ci95_low": row["fixed_seed_image_bootstrap"]["ci95"][0],
         "ci95_high": row["fixed_seed_image_bootstrap"]["ci95"][1]} for row in result["effects"]])
    principal = [
        ("contrast", "D-B", "four8_gain_change__four8_vs_clean_refresh"),
        ("model", "B", "four8_test_recovery__four8_vs_clean_refresh"),
        ("model", "B", "four8_test_recovery__four8_vs_original"),
        ("model", "B", "geometry_gap_change__matched_vs_clean_refresh"),
        ("contrast", "E-C", "four8_gain_change__four8_vs_clean_refresh"),
    ]
    lines = ["# Train-only BN control", "",
             f"Completed {result['completed_branches']}/36 refreshed branches, with 12 verified original prediction archives.",
             "Each branch uses the same 3840 training images in 30 complete batches of 128. "
             "The calibration rule resets BN statistics and cumulatively averages batch moments; all learned parameters are frozen.",
             "Test views are original geometry clean, square16 repeat0, and four8 repeat0. Original outputs are read from their verified archive.", "",
             "| Target | Paired effect | Seeds | Mean ± seed SD (pp) | Conditional image 95% CI (pp) |",
             "|---|---|---:|---:|---:|"]
    for family, target, name in principal:
        row = next((r for r in result["effects"] if (r["family"], r["target"], r["effect"]) == (family, target, name)), None)
        if row:
            low, high = row["fixed_seed_image_bootstrap"]["ci95"]
            sd = "" if row["sample_std"] is None else f" ± {row['sample_std'] * 100:.2f}"
            lines.append(f"| {target} | {name} | {row['n_seeds']} | {row['mean'] * 100:+.2f}{sd} | [{low * 100:+.2f}, {high * 100:+.2f}] |")
    lines += ["", "Positive recovery means higher accuracy after that refresh. Positive D-B gain change means "
              "the Cutout advantage grows after four8 calibration compared with clean calibration. "
              "Geometry gap is four8-test accuracy minus square16-test accuracy.",
              "BatchNorm running variance is the cumulative average of unbiased within-batch variances, "
              "rather than the variance of all pooled activation samples. All layers are refreshed together using batch statistics.",
              "Image bootstrap intervals condition on fixed weights, the fixed calibration subset/order, and repeat0 masks. "
              "They preserve model/branch pairing. Seed SD summarizes three trained models; intervals are unadjusted for multiplicity.",
              "This is an exploratory follow-up after previous test results. A recovery supports sensitivity to the chosen BN statistics, "
              "and does not identify BN shift as the sole mechanism.",
              f"Related work: [Schneider et al., NeurIPS 2020]({CITATION}). Their corruption adaptation motivates "
              "the control; this experiment calibrates on original training-partition images transformed by the registered masks.", ""]
    temporary = output / "summary.md.tmp"
    temporary.write_text("\n".join(lines), encoding="utf-8")
    temporary.replace(output / "summary.md")


def plot_results(output, result):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), constrained_layout=True)
    for group in "BCDE":
        for branch, x in (("original", 0), ("clean", 1), ("square16", 2), ("four8", 3)):
            values = [row["accuracy"] * 100 for row in result["accuracy"]
                      if row["group"] == group and row["branch"] == branch and row["view"] == "four8"]
            if len(values) == 3:
                axes[0].errorbar(x + ("BCDE".index(group) - 1.5) * .035, statistics.mean(values),
                                 yerr=statistics.stdev(values), fmt="o", label=group if x == 0 else None)
    axes[0].set(xticks=range(4), xticklabels=("Original", "Clean BN", "Square BN", "Four BN"),
                ylabel="Four8 test accuracy (%)", title="Fixed weights; mean and training-seed SD")
    axes[0].legend()
    for index, target in enumerate(("D-B", "E-C")):
        row = next(r for r in result["effects"] if r["target"] == target
                   and r["effect"] == "four8_gain_change__four8_vs_clean_refresh")
        low, high = np.asarray(row["fixed_seed_image_bootstrap"]["ci95"]) * 100
        point = row["mean"] * 100
        axes[1].errorbar(point, index, xerr=[[max(0, point - low)], [max(0, high - point)]], fmt="o")
    axes[1].axvline(0, color="gray", linestyle="--")
    axes[1].set(yticks=(0, 1), yticklabels=("D-B", "E-C"),
                xlabel="Change in model gain (percentage points)",
                title="Four8 vs clean BN calibration on Four8 test")
    fig.savefig(output / "bn_control.png", dpi=180)
    plt.close(fig)


def design():
    return {"schema": SCHEMA, "seed": SEED, "calibration_samples": CALIBRATION_IMAGES,
            "per_class": PER_CLASS, "batch_size": BATCH_SIZE, "calibration_batches": 30,
            "branches": BRANCHES, "test_views": TEST_VIEWS, "geometry_archive_rows": ORIGINAL_ROWS,
            "selection": "From each class's saved train_indices, choose 384 without replacement using "
                         "SeedSequence([20261127,1,class]). Labels serve stratification only. Assign each template "
                         "96 times per class using SeedSequence([20261127,2,class]); shuffle common image order "
                         "with SeedSequence([20261127,3]). Shared across all models and refresh branches.",
            "refresh": "Independent original state per branch. model.eval(), parameters.requires_grad=False, "
                       "only BatchNorm train(); reset_running_stats(); momentum=None; one pass of 30 full batches. "
                       "No gradients, optimizer, augmentation, or held-out-image calibration. Evaluate all layers in eval mode.",
            "bn_variance": "Cumulative mean of each equally sized batch's unbiased variance. Not exact pooled population variance.",
            "primary": "(D_fourBN-B_fourBN) on four8 minus (D_cleanBN-B_cleanBN) on four8, paired by image and seed.",
            "secondary": "B four8 recovery, geometry gap and its change under matched refresh, E-C control, and clean/square views.",
            "bootstrap": {"draws": BOOTSTRAP_DRAWS, "unit": "original test image",
                          "method": "Paired percentile image bootstrap; preserve all branches, models, fixed seeds per image."},
            "interpretation": "Exploratory train-only calibration follow-up after prior test inspection. One fixed calibration "
                              "subset/order and repeat0 masks, no intervention tuning. Changes diagnose sensitivity to BN buffers "
                              "under this rule, not unique causal attribution or an independent generalization benchmark.",
            "reference": CITATION}


def evaluate(manifest_path, geometry_output, output, device="auto", marker=None, threads=4):
    marker = Path(marker).resolve() if marker else None
    geometry.pause(marker)
    torch.set_num_threads(threads)
    manifest_path, manifest, manifest_sha = _validated_manifest(manifest_path)
    entries = geometry.frozen_entries(manifest)
    geometry_output, output = Path(geometry_output).resolve(), Path(output).resolve()
    protected = [geometry_output, *(Path(entry["run_dir"]).resolve() for entry in entries)]
    if any(output == parent or parent in output.parents for parent in protected):
        raise ValueError("Select an independent output directory outside frozen runs and original geometry output.")
    header = geometry_header(geometry_output, manifest_sha, entries)
    selected_device = _device(device)
    if selected_device.type == "cuda" and selected_device.index is None:
        selected_device = torch.device("cuda", torch.cuda.current_device())
    runtime = geometry.configure_runtime(selected_device, threads)
    if runtime != header["protocol"]["registration"]["runtime"]:
        raise ValueError("Match the original geometry runtime to reuse original predictions in a paired control.")
    files = [Path(__file__), PROJECT_ROOT / "scripts/evaluate_mask_geometry.py"]
    files += [PROJECT_ROOT / "cifar_lab" / name for name in ("data.py", "models.py", "study.py")]
    registration = {"manifest_sha256": manifest_sha, "geometry_complete_sha256": header["complete_sha256"],
                    "geometry_identity": header["binding"]["identity"], "runtime": runtime,
                    "source_sha256": {path.name: digest_file(path) for path in files}, **design()}
    identity = _canonical_hash(registration)
    output.mkdir(parents=True, exist_ok=True)
    with geometry.run_lock(output):
        protocol = output / "protocol.json"
        if protocol.exists():
            old = read_json(protocol)
            if old.get("identity") != identity or _canonical_hash(old["registration"]) != identity:
                raise ValueError("Output protocol differs. Use the identical script/runtime or a separate output path.")
        else:
            write_json(protocol, {"identity": identity, "registered_utc": utc_now(), "registration": registration})
        geometry.pause(marker)
        roots = {(PROJECT_ROOT / entry["config"]["data_root"]).resolve() for entry in entries}
        if len(roots) != 1:
            raise ValueError("The control requires one shared official dataset directory.")
        root = next(iter(roots))
        if not (root / "cifar-10-python.tar.gz").is_file():
            raise FileNotFoundError("The existing verified official archive is required.")
        train_images, train_labels, _, _ = load_arrays(root, synthetic=False, include_test=False)
        first = entries[0]
        split = _verify_data_binding(first, read_json(Path(first["run_dir"]) / "run.json"), train_images, train_labels, root)
        plan = calibration_plan(train_labels, split)
        plan_sha = array_digest(plan)
        plan_file = output / "calibration_plan.npz"
        if plan_file.exists():
            with np.load(plan_file, allow_pickle=False) as saved:
                if array_digest({name: saved[name] for name in saved.files}) != plan_sha:
                    raise ValueError("Saved calibration indices/templates/order changed.")
        else:
            save_arrays(plan_file, plan)
        plan_info = {"array_content_sha256": plan_sha, "file_sha256": digest_file(plan_file),
                     "samples": CALIBRATION_IMAGES, "class_counts": np.bincount(plan["labels_for_stratification_only"], minlength=10).tolist(),
                     "train_only": True, "validation_overlap": 0,
                     "test_images_accessed_for_calibration_selection": False}
        plan_info_path = output / "calibration_plan.json"
        if plan_info_path.exists() and read_json(plan_info_path) != plan_info:
            raise ValueError("Calibration plan binding changed.")
        write_json(plan_info_path, plan_info)
        geometry.pause(marker)
        duplicate_images, duplicate_labels, images, labels = load_arrays(root, synthetic=False, include_test=True)
        del duplicate_images, duplicate_labels
        if images is None or labels is None or images.shape != (TEST_IMAGES, 32, 32, 3) or labels.shape != (TEST_IMAGES,):
            raise ValueError("Expected all official test images.")
        test_sha = geometry._test_hash(images, labels)
        if test_sha != header["binding"]["test_sha256"]:
            raise ValueError("Official test-image bytes/order differ from the geometry archive.")
        if not np.array_equal(split["mean"], header["binding"]["normalization_mean"]) or not np.array_equal(
                split["std"], header["binding"]["normalization_std"]):
            raise ValueError("Original geometry and train-only control normalization differ.")
        with np.load(geometry_output / "mask_layouts.npz", allow_pickle=False) as saved:
            masks = {name: saved[name][0].copy() for name in ("square16", "four8")}
        originals = {entry["run_id"]: recover_original(geometry_output, header, entry, labels) for entry in entries}
        binding = {"identity": identity, "test_sha256": test_sha, "calibration_sha256": plan_sha,
                   "geometry_mask_file_sha256": header["binding"]["mask_file_sha256"]}
        write_json(output / "dataset_binding.json", binding)
        predictions_dir = output / "predictions"
        predictions_dir.mkdir(exist_ok=True)
        calibrated, audits = {}, {}
        for entry in entries:
            for branch in BRANCHES:
                geometry.pause(marker)
                name = f"{entry['run_id']}__{branch}"
                path = predictions_dir / f"{name}.npz"
                metadata = path.with_suffix(".json")
                expected = {"run_id": entry["run_id"], "branch": branch,
                            "checkpoint_sha256": entry["checkpoint_sha256"], **binding}
                if metadata.exists():
                    info = read_json(metadata)
                    if info["binding"] != expected or not path.is_file() or info["archive_sha256"] != digest_file(path):
                        raise ValueError(f"Branch cache binding/hash mismatch: {name}")
                    with np.load(path, allow_pickle=False) as saved:
                        if (not np.array_equal(saved["y_true"], labels)
                                or not np.array_equal(saved["image_indices"], np.arange(TEST_IMAGES))
                                or not np.array_equal(saved["view_names"], TEST_VIEWS)):
                            raise ValueError("Branch cache has changed test order/views.")
                        prediction = saved["y_pred"].copy()
                        buffers = {key[4:]: torch.from_numpy(saved[key].copy()) for key in saved.files if key.startswith("bn__")}
                    if tensor_hash(buffers) != info["audit"]["bn_buffer_sha256"] or not info["audit"]["only_bn_buffers_changed"]:
                        raise ValueError("Archived BN audit/buffers disagree.")
                    print(f"Reused {name}", flush=True)
                else:
                    print(f"Refreshing/evaluating {name}: 3840 train calibration + 30000 held-out test views", flush=True)
                    started = time.perf_counter()
                    prediction, buffers, audit = evaluate_branch(entry, branch, train_images, images, split, plan, masks, selected_device, marker)
                    save_arrays(path, {"y_true": labels, "y_pred": prediction, "image_indices": np.arange(TEST_IMAGES),
                                       "view_names": np.asarray(TEST_VIEWS),
                                       **{"bn__" + key: value.numpy() for key, value in buffers.items()}})
                    info = {"binding": expected, "archive_sha256": digest_file(path), "audit": audit,
                            "seconds": time.perf_counter() - started, "completed_utc": utc_now()}
                    write_json(metadata, info)
                if prediction.shape != (3, TEST_IMAGES) or prediction.dtype != np.uint8 or np.any(prediction >= 10):
                    raise ValueError("Invalid refreshed branch predictions.")
                calibrated[entry["run_id"], branch] = prediction
                audits[name] = info
                result = {"identity": identity, "manifest_sha256": manifest_sha, "completed_branches": len(calibrated),
                          "expected_branches": 36, "calibration": plan_info, "binding": binding,
                          "branch_audits": audits, **summarize(entries, originals, calibrated, labels)}
                write_reports(output, result)
                print("  accuracy clean/square16/four8 (%) " +
                      "/".join(f"{100 * np.mean(row == labels):.2f}" for row in prediction), flush=True)
        plot_results(output, result)
        artifact_files = [path for path in output.rglob("*") if path.is_file()
                          and path.name not in {".training.lock", "evaluation_complete.json"}]
        write_json(output / "evaluation_complete.json", {
            "identity": identity, "completed_utc": utc_now(), "completed_branches": 36,
            "artifact_sha256": {path.relative_to(output).as_posix(): digest_file(path) for path in artifact_files}})
    return result


def self_test():
    torch.set_num_threads(2)
    model = nn.Sequential(nn.BatchNorm2d(2), nn.Dropout(.9))
    model[0].weight.data[:] = torch.tensor([1.5, .75])
    state = {name: value.clone() for name, value in model.state_dict().items()}
    batches = [torch.arange(32, dtype=torch.float32).reshape(4, 2, 2, 2) + shift for shift in (0, 20, -10)]
    buffers, audit = recalibrate(model, state, batches)
    expected_mean = torch.stack([batch.mean((0, 2, 3)) for batch in batches]).mean(0)
    expected_var = torch.stack([batch.var((0, 2, 3), unbiased=True) for batch in batches]).mean(0)
    torch.testing.assert_close(buffers["0.running_mean"], expected_mean)
    torch.testing.assert_close(buffers["0.running_var"], expected_var)
    assert audit["batches"] == 3 and audit["only_bn_buffers_changed"]
    assert not model[1].training and all(not p.requires_grad for p in model.parameters())
    np.testing.assert_allclose(model_effects({
        "clean": np.array([[1, 0], [0, 1], [0, 0]]),
        "square16": np.array([[1, 0], [1, 1], [1, 0]]),
        "four8": np.array([[1, 0], [0, 0], [1, 1]])})[
            "geometry_gap_change__matched_vs_clean_refresh"], [0, 1])
    labels = np.repeat(np.arange(10), 500)
    train = np.concatenate([np.arange(cls * 500, cls * 500 + 450) for cls in range(10)])
    split = {"train_indices": train, "val_indices": np.setdiff1d(np.arange(5000), train)}
    first, second = calibration_plan(labels, split), calibration_plan(labels, split)
    assert array_digest(first) == array_digest(second)
    assert len(first["train_indices_in_batch_order"]) == 3840
    for cls in range(10):
        selected = first["labels_for_stratification_only"] == cls
        assert np.array_equal(np.bincount(first["template_ids"][selected]), np.repeat(96, 4))
    print("CPU self-test passed: cumulative BN moments, frozen affine parameters, eval-only Dropout, train-only balanced sampling, geometry score.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--geometry-output", type=Path, default=PROJECT_ROOT / "reports/supplementary/mask_geometry")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "reports/supplementary/bn_control")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--pause-path", type=Path)
    parser.add_argument("--threads", type=int, default=4, choices=range(1, 33))
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return 0
    if args.manifest is None:
        parser.error("--manifest is required")
    try:
        result = evaluate(args.manifest, args.geometry_output, args.output, args.device, args.pause_path, args.threads)
    except InterruptedError as exc:
        print(exc, flush=True)
        return 130
    print(f"Finished {result['completed_branches']}/36 independent BN refresh branches: {args.output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
