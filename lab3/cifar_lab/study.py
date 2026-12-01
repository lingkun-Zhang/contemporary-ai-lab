"""Validation-led experiment freezing and explicitly gated final-test access.

The manifest freezes local checkpoints, configuration, split, and validation
selection before any test batch is requested. Test metrics never select the
primary run. Evaluation writes new artifacts; training records are immutable.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader

from .common import PROJECT_ROOT, read_json, source_fingerprint, utc_now, write_json
from .data import CLASS_NAMES, ImageDataset, digest_file, load_arrays, prepare_split
from .evaluation import save_evaluation_artifacts
from .explain import save_gradcam_grid
from .models import build_model, get_target_layer

SELECTION_RULE = "maximum validation accuracy; ties: minimum validation loss, then run_id"
MANIFEST_SCHEMA = "cifar-lab-frozen-study-v1"
SOURCE_HASH_SCOPE = {
    "training": "__init__.py, common.py, config.py, data.py, models.py, trainer.py",
    "evaluation": "all Python source files directly inside cifar_lab",
    "comparison": "Compare current_training_source_sha256 with the run's training_source_sha256; never compare the full-package evaluation hash with a training-only hash.",
}


def _canonical_hash(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False, allow_nan=False).encode("utf-8")).hexdigest()


def _checkpoint(path: Path) -> dict[str, Any]:
    # best.pt contains tensor weights and ordinary JSON-like metadata, unlike
    # last.pt's Python/NumPy RNG state. Restricted loading is sufficient here.
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or not isinstance(payload.get("model"), Mapping):
        raise ValueError(f"Invalid best checkpoint: {path}")
    if not isinstance(payload.get("metadata"), dict):
        raise ValueError(f"Checkpoint has no training metadata: {path}")
    return payload


def _split(path: Path, production: bool) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as archive:
        required = {"train_indices", "val_indices", "mean", "std"}
        if not required.issubset(archive.files):
            raise ValueError(f"Incomplete saved split: {path}")
        result = {key: archive[key].copy() for key in sorted(required)}
    train, val, mean, std = (result[key] for key in ("train_indices", "val_indices", "mean", "std"))
    for name, indices in (("train", train), ("validation", val)):
        if indices.ndim != 1 or indices.dtype.kind not in "iu" or len(indices) == 0 or np.any(indices < 0):
            raise ValueError(f"Invalid {name} indices in {path}")
        if len(np.unique(indices)) != len(indices):
            raise ValueError(f"Duplicate {name} indices in {path}")
    if np.intersect1d(train, val).size:
        raise ValueError(f"Training and validation overlap in {path}")
    if mean.shape != (3,) or std.shape != (3,) or not np.isfinite(mean).all() or not np.isfinite(std).all():
        raise ValueError(f"Invalid normalization statistics in {path}")
    if np.any(mean < 0) or np.any(mean > 1) or np.any(std <= 0) or np.any(std > 1):
        raise ValueError(f"Invalid normalization range in {path}")
    if production and (len(train) != 45_000 or len(val) != 5_000
                       or not np.array_equal(np.sort(np.concatenate((train, val))), np.arange(50_000))):
        raise ValueError("Final-test studies require the complete official 45,000/5,000 split.")
    return result


def _split_content_hash(split: Mapping[str, np.ndarray]) -> str:
    value = hashlib.sha256()
    for key in sorted(split):
        array = np.ascontiguousarray(split[key])
        value.update(key.encode("ascii"))
        value.update(array.dtype.str.encode("ascii"))
        value.update(str(array.shape).encode("ascii"))
        value.update(memoryview(array).cast("B"))
    return value.hexdigest()


def _inspect_run(run_dir: str | Path, production: bool = True) -> tuple[dict[str, Any], dict[str, Any]]:
    directory = Path(run_dir).expanduser().resolve()
    paths = {key: directory / name for key, name in (
        ("run", "run.json"), ("config", "config.json"), ("checkpoint", "best.pt"), ("split", "split.npz"))}
    if not directory.is_dir() or not all(path.is_file() for path in paths.values()):
        raise ValueError(f"Run requires run.json, config.json, best.pt, and split.npz: {directory}")
    initial_hashes = {key: digest_file(path) for key, path in paths.items()}
    metadata = read_json(paths["run"])
    config = read_json(paths["config"])
    if not isinstance(metadata, dict) or not isinstance(config, dict):
        raise ValueError("Run and configuration files must be JSON objects.")
    if production:
        if metadata.get("diagnostic") is not False or metadata.get("synthetic") is not False:
            raise ValueError("Diagnostic or synthetic runs cannot enter a final-test study.")
        if metadata.get("status") != "completed":
            raise ValueError("Only completed training runs can be frozen for final testing.")
        if metadata.get("limit_train") is not None or metadata.get("limit_val") is not None:
            raise ValueError("Subset runs cannot enter a final-test study.")
        if metadata.get("data_source") != "official_CIFAR10_verified_md5":
            raise ValueError("A final-test study requires verified official CIFAR-10 training data.")
        if metadata.get("test_data_accessed") is not False:
            raise ValueError("Training metadata must explicitly declare no test-data access.")
        if metadata.get("train_samples") != 45_000 or metadata.get("val_samples") != 5_000:
            raise ValueError("Subset sample counts are not eligible for final testing.")
        if metadata.get("epoch") != config.get("epochs"):
            raise ValueError("Completed run epoch does not match its frozen training budget.")
    elif metadata.get("status") == "preparing":
        raise ValueError("No trained validation checkpoint is available yet.")
    if metadata.get("config") != config:
        raise ValueError("run.json and config.json disagree.")
    if config.get("model") not in {"tinycnn", "resnet18", "se_resnet18"}:
        raise ValueError("The saved run has an unsupported model.")
    payload = _checkpoint(paths["checkpoint"])
    checkpoint_metadata = payload["metadata"]
    for key in ("config", "seed", "diagnostic", "synthetic", "limit_train", "limit_val",
                "split_signature", "source_sha256"):
        if key not in metadata or checkpoint_metadata.get(key) != metadata[key]:
            raise ValueError(f"Best checkpoint and run metadata disagree on {key}.")
    for key in ("split_signature", "source_sha256"):
        value = metadata.get(key)
        if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
            raise ValueError(f"Missing or malformed {key}.")
    epoch = payload.get("epoch")
    val_accuracy, val_loss = payload.get("val_accuracy"), payload.get("val_loss")
    if (not isinstance(epoch, int) or isinstance(epoch, bool) or epoch < 1
            or not isinstance(val_accuracy, (int, float)) or not math.isfinite(val_accuracy)
            or not 0 <= val_accuracy <= 1 or not isinstance(val_loss, (int, float))
            or not math.isfinite(val_loss) or val_loss < 0):
        raise ValueError("Checkpoint validation selection values are invalid.")
    if (metadata.get("best_epoch") != epoch or metadata.get("best_val_accuracy") != val_accuracy
            or metadata.get("best_val_loss") != val_loss):
        raise ValueError("Best checkpoint does not match the run's recorded validation winner.")
    split = _split(paths["split"], production)
    if not np.allclose(split["mean"], metadata.get("normalization_mean"), rtol=0, atol=1e-12):
        raise ValueError("Saved split mean and run metadata disagree.")
    if not np.allclose(split["std"], metadata.get("normalization_std"), rtol=0, atol=1e-12):
        raise ValueError("Saved split standard deviation and run metadata disagree.")
    final_hashes = {key: digest_file(path) for key, path in paths.items()}
    if initial_hashes != final_hashes:
        raise ValueError("Run files changed while inspected; retry once training has stopped writing.")
    entry = {
        "run_id": directory.name, "run_dir": str(directory), "model": config["model"],
        "seed": metadata["seed"], "config": config, "config_sha256": initial_hashes["config"],
        "run_json_sha256": initial_hashes["run"], "checkpoint_path": str(paths["checkpoint"]),
        "checkpoint_sha256": initial_hashes["checkpoint"], "split_sha256": initial_hashes["split"],
        "split_content_sha256": _split_content_hash(split), "split_signature": metadata["split_signature"],
        "training_source_sha256": metadata["source_sha256"], "best_epoch": epoch,
        "val_accuracy": float(val_accuracy), "val_loss": float(val_loss),
    }
    return entry, metadata


def freeze_runs(run_dirs: Sequence[str | Path], manifest_path: str | Path) -> dict[str, Any]:
    """Freeze completed official runs and choose the primary by validation only.

    No image arrays, training batches, or test batches are opened by this call.
    Existing manifests are never overwritten. Run names must be unique.
    """
    if isinstance(run_dirs, (str, Path)) or not run_dirs:
        raise ValueError("Provide a nonempty sequence of run directories.")
    destination = Path(manifest_path).expanduser().resolve()
    if destination.exists():
        raise FileExistsError(f"A frozen manifest already exists: {destination}")
    entries = [_inspect_run(path, production=True)[0] for path in run_dirs]
    if len({entry["run_dir"] for entry in entries}) != len(entries) or len({entry["run_id"] for entry in entries}) != len(entries):
        raise ValueError("Each frozen run must have a unique directory and run_id.")
    if len({entry["split_signature"] for entry in entries}) != 1 or len({entry["split_content_sha256"] for entry in entries}) != 1:
        raise ValueError("All runs must use the same verified split and normalization statistics.")
    entries.sort(key=lambda entry: entry["run_id"])
    primary = min(entries, key=lambda entry: (-entry["val_accuracy"], entry["val_loss"], entry["run_id"]))
    manifest = {
        "schema": MANIFEST_SCHEMA, "status": "frozen", "created_utc": utc_now(),
        "freeze_source_sha256": source_fingerprint(),
        "freeze_source_sha256_scope": SOURCE_HASH_SCOPE["evaluation"], "selection_rule": SELECTION_RULE,
        "primary_by_validation": primary["run_id"], "split_signature": primary["split_signature"],
        "test_data_accessed": False, "runs": entries,
        "protocol": "All models/configurations/checkpoints were frozen before final-test access; do not tune using test results.",
    }
    manifest["payload_sha256"] = _canonical_hash(manifest)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("x", encoding="utf-8") as stream:
        json.dump(manifest, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
    return manifest


def _validated_manifest(manifest_path: str | Path) -> tuple[Path, dict[str, Any], str]:
    path = Path(manifest_path).expanduser().resolve()
    manifest_hash = digest_file(path)
    manifest = read_json(path)
    if not isinstance(manifest, dict) or manifest.get("schema") != MANIFEST_SCHEMA or manifest.get("status") != "frozen":
        raise ValueError("Final testing requires a supported frozen study manifest.")
    checksum = manifest.get("payload_sha256")
    if checksum != _canonical_hash({key: value for key, value in manifest.items() if key != "payload_sha256"}):
        raise ValueError("Frozen manifest content has changed.")
    entries = manifest.get("runs")
    if not isinstance(entries, list) or not entries:
        raise ValueError("The manifest contains no runs.")
    if len({entry.get("run_id") for entry in entries}) != len(entries):
        raise ValueError("The manifest contains duplicate run identifiers.")
    if manifest.get("test_data_accessed") is not False or manifest.get("selection_rule") != SELECTION_RULE:
        raise ValueError("The frozen test-access or selection protocol is invalid.")
    # Validate every run and every state_dict BEFORE the first include_test=True.
    for expected in entries:
        current, _ = _inspect_run(expected["run_dir"], production=True)
        if current != expected:
            raise ValueError(f"Frozen run files or metadata changed: {expected.get('run_id')}")
        model = build_model(current["model"])
        model.load_state_dict(_checkpoint(Path(current["checkpoint_path"]))["model"], strict=True)
        del model
    primary = min(entries, key=lambda entry: (-entry["val_accuracy"], entry["val_loss"], entry["run_id"]))
    if manifest.get("primary_by_validation") != primary["run_id"]:
        raise ValueError("Primary run does not follow the frozen validation-only selection rule.")
    if any(entry["split_signature"] != manifest.get("split_signature") for entry in entries):
        raise ValueError("Frozen runs disagree on their split signature.")
    if len({entry["split_content_sha256"] for entry in entries}) != 1:
        raise ValueError("Frozen runs disagree on their split arrays.")
    if digest_file(path) != manifest_hash:
        raise ValueError("Manifest changed during validation.")
    return path, manifest, manifest_hash


def _device(requested: str) -> torch.device:
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    selected = torch.device(requested)
    if selected.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable.")
    if selected.type not in {"cpu", "cuda"}:
        raise ValueError("This study supports CPU or CUDA evaluation.")
    return selected


def _verify_data_binding(entry: Mapping[str, Any], metadata: Mapping[str, Any], images: np.ndarray,
                         labels: np.ndarray, data_root: Path) -> dict[str, np.ndarray]:
    saved = _split(Path(entry["run_dir"]) / "split.npz", production=not metadata["diagnostic"])
    train, val, mean, std, signature = prepare_split(data_root, images, labels,
                                                   entry["config"]["split_seed"], metadata["synthetic"])
    if signature != entry["split_signature"] or not np.array_equal(saved["mean"], mean) or not np.array_equal(saved["std"], std):
        raise ValueError("Run normalization/split signature does not match the verified loaded dataset.")
    if not np.isin(saved["train_indices"], train).all() or not np.isin(saved["val_indices"], val).all():
        raise ValueError("Run indices do not belong to their declared training/validation partition.")
    return saved


def _predict(entry: Mapping[str, Any], dataset: ImageDataset, device: torch.device):
    torch.set_num_threads(entry["config"]["threads"])
    model = build_model(entry["model"])
    model.load_state_dict(_checkpoint(Path(entry["checkpoint_path"]))["model"], strict=True)
    model = model.to(device).eval()
    if device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)
    loader = DataLoader(dataset, batch_size=entry["config"]["batch_size"], shuffle=False,
                        num_workers=0, pin_memory=device.type == "cuda")
    targets, probabilities, indices = [], [], []
    started = time.perf_counter()
    with torch.no_grad():
        for inputs, labels, original_indices in loader:
            inputs = inputs.to(device, non_blocking=True)
            if device.type == "cuda":
                inputs = inputs.contiguous(memory_format=torch.channels_last)
            logits = model(inputs)
            probabilities.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
            targets.append(labels.numpy())
            indices.append(original_indices.numpy())
    if device.type == "cuda":
        torch.cuda.synchronize()
    return model, np.concatenate(targets), np.concatenate(probabilities), np.concatenate(indices), time.perf_counter() - started


def _explain(model, dataset, raw_images, targets, probabilities, positions, output, device,
             selection_metadata):
    predictions = probabilities.argmax(axis=1)
    selected_indices = dataset.indices[positions]
    selection = {
        **selection_metadata, "dataset_positions": [int(value) for value in positions],
        "image_indices": selected_indices.tolist(), "true_labels": targets[positions].tolist(),
        "predicted_labels": predictions[positions].tolist(),
        "target_layer": "stage3" if model.model_name == "tinycnn" else "layer3[-1]",
        "limitation": "Illustrative selected examples; coarse CAM is not precise localization or causal evidence.",
    }
    write_json(output / "gradcam_selection.json", selection)
    inputs = torch.stack([dataset[int(position)][0] for position in positions]).to(device)
    return save_gradcam_grid(model, get_target_layer(model), inputs, raw_images[selected_indices],
                             targets[positions], predictions[positions], CLASS_NAMES, output / "gradcam.png")


def validation_evaluate(run_dir: str | Path, device: str = "auto") -> dict[str, Any]:
    """Evaluate a best checkpoint on its saved validation indices, never test.

    Diagnostic/synthetic runs are allowed here and explicitly labeled. This
    function does not freeze a final study or change any training metadata.
    """
    entry, metadata = _inspect_run(run_dir, production=False)
    selected_device = _device(device)
    root = (PROJECT_ROOT / entry["config"]["data_root"]).resolve()
    images, labels, test_images, test_labels = load_arrays(root, synthetic=metadata["synthetic"], include_test=False)
    if test_images is not None or test_labels is not None:
        raise RuntimeError("Validation data loader unexpectedly returned test data.")
    split = _verify_data_binding(entry, metadata, images, labels, root)
    dataset = ImageDataset(images, labels, split["val_indices"], split["mean"], split["std"])
    model, targets, probabilities, indices, seconds = _predict(entry, dataset, selected_device)
    output = Path(entry["run_dir"]) / "evaluation" / "val"
    current_training_sha = source_fingerprint(training_only=True)
    result = save_evaluation_artifacts(output, targets, probabilities, CLASS_NAMES,
        image_indices=indices, images=images[indices], metadata={
            "split": "validation", "diagnostic": metadata["diagnostic"], "synthetic": metadata["synthetic"],
            "data_source": metadata["data_source"], "test_data_accessed": False,
            "selection_rule": metadata["selection_rule"], "run_id": entry["run_id"],
            "checkpoint_sha256": entry["checkpoint_sha256"], "training_source_sha256": entry["training_source_sha256"],
            "evaluation_source_sha256": source_fingerprint(), "current_training_source_sha256": current_training_sha,
            "source_changed_since_training": current_training_sha != entry["training_source_sha256"],
            "source_hash_scope": SOURCE_HASH_SCOPE, "inference_precision": "float32; no autocast",
            "device": str(selected_device), "inference_seconds": seconds, "created_utc": utc_now(),
        })
    predictions = probabilities.argmax(axis=1)
    positions = np.concatenate((np.flatnonzero(predictions == targets)[:3], np.flatnonzero(predictions != targets)[:3]))
    _explain(model, dataset, images, targets, probabilities, positions, output, selected_device,
             {"rule": "First three correct and first three incorrect validation examples in source-index order"})
    return result


def _check_evaluation_pause(pause_path: str | Path | None) -> None:
    if pause_path is not None and Path(pause_path).expanduser().exists():
        raise InterruptedError(f"Evaluation paused by {Path(pause_path).expanduser().resolve()}; completed model artifacts were preserved. Resume with the same frozen manifest.")


def _evaluation_files(metrics: Mapping[str, Any]) -> list[str]:
    files = sorted(set(metrics.get("artifact_files", [])) |
                   {"metrics.json", "predictions.npz", "gradcam.png", "gradcam.npz", "gradcam_selection.json"})
    if any(not isinstance(name, str) or Path(name).name != name for name in files):
        raise ValueError("Evaluation artifact names must be plain filenames.")
    return files


def _mark_evaluation_complete(output: Path, entry: Mapping[str, Any], metrics: Mapping[str, Any],
                              manifest_hash: str) -> None:
    write_json(output / "evaluation_complete.json", {
        "manifest_sha256": manifest_hash, "checkpoint_sha256": entry["checkpoint_sha256"],
        "run_id": entry["run_id"], "completed_utc": utc_now(),
        "artifact_sha256": {name: digest_file(output / name) for name in _evaluation_files(metrics)},
    })


def _completed_evaluation(output: Path, entry: Mapping[str, Any], manifest_hash: str):
    """Reuse only a completely written, hash-verified result of this protocol."""
    marker_path = output / "evaluation_complete.json"
    if not marker_path.is_file() or not (output / "metrics.json").is_file():
        return None
    try:
        marker = read_json(marker_path)
        metrics = read_json(output / "metrics.json")
        metadata = metrics.get("metadata", {})
        if (marker.get("manifest_sha256") != manifest_hash
                or marker.get("checkpoint_sha256") != entry["checkpoint_sha256"]
                or marker.get("run_id") != entry["run_id"]
                or metadata.get("manifest_sha256") != manifest_hash
                or metadata.get("checkpoint_sha256") != entry["checkpoint_sha256"]
                or metrics.get("num_samples") != 10_000 or metadata.get("test_data_accessed") is not True
                or metadata.get("diagnostic") is not False or metadata.get("synthetic") is not False):
            return None
        files = _evaluation_files(metrics)
        if set(marker.get("artifact_sha256", {})) != set(files):
            return None
        if any(not (output / name).is_file() or digest_file(output / name) != marker["artifact_sha256"][name] for name in files):
            return None
        return metrics
    except (OSError, ValueError, TypeError, AttributeError):
        return None


def _evaluation_result(entry: Mapping[str, Any], metrics: Mapping[str, Any], output: Path,
                        primary: str, reused: bool) -> dict[str, Any]:
    return {"run_id": entry["run_id"], "model": entry["model"], "seed": entry["seed"],
            "is_primary": entry["run_id"] == primary,
            "frozen_val_accuracy": entry["val_accuracy"], "test_accuracy": metrics["accuracy"],
            "metrics_path": str(output / "metrics.json"), "reused_saved_evaluation": reused}


def evaluate_manifest(manifest_path: str | Path, device: str = "auto",
                      pause_path: str | Path | None = None) -> dict[str, Any]:
    """Evaluate immutable frozen runs on the complete official held-out test set.

    All integrity checks finish before test access. The primary run, chosen by
    validation, supplies a shared set of illustrative CAM indices for every
    model. No model is selected or ranked by its test accuracy. An optional
    disk pause marker is checked before preflight, at model boundaries, and
    before loading data. A current model finishes its artifacts before the
    next boundary; completed, hash-verified models are reused on resumption.
    """
    _check_evaluation_pause(pause_path)
    path, manifest, manifest_hash = _validated_manifest(manifest_path)
    _check_evaluation_pause(pause_path)
    selected_device = _device(device)
    entries = sorted(manifest["runs"], key=lambda entry: (entry["run_id"] != manifest["primary_by_validation"], entry["run_id"]))
    for entry in entries:
        previous_path = Path(entry["run_dir"]) / "evaluation" / "test" / "metrics.json"
        if previous_path.exists():
            previous = read_json(previous_path)
            if previous.get("metadata", {}).get("manifest_sha256") != manifest_hash:
                raise ValueError("Existing test results belong to another frozen protocol; do not overwrite them.")
    results = []
    cache = {}
    shared_positions = None
    primary_predictions = None
    evaluation_sha = source_fingerprint()
    current_training_sha = source_fingerprint(training_only=True)
    for entry in entries:
        _check_evaluation_pause(pause_path)
        output = Path(entry["run_dir"]) / "evaluation" / "test"
        previous = _completed_evaluation(output, entry, manifest_hash)
        if previous is not None:
            selection = read_json(output / "gradcam_selection.json")
            saved_positions = np.asarray(selection["dataset_positions"], dtype=np.int64)
            if shared_positions is None:
                with np.load(output / "predictions.npz", allow_pickle=False) as saved:
                    primary_predictions = saved["y_pred"].copy()
                    saved_indices = saved["image_indices"]
                if (primary_predictions.shape != (10_000,)
                        or not np.array_equal(saved_indices, np.arange(10_000))
                        or saved_positions.ndim != 1 or len(saved_positions) == 0
                        or np.any(saved_positions < 0) or np.any(saved_positions >= 10_000)):
                    raise ValueError("Saved primary evaluation has invalid prediction or explanation indices.")
                shared_positions = saved_positions
            if (np.array_equal(saved_positions, shared_positions)
                    and selection.get("selection_source_run") == manifest["primary_by_validation"]):
                results.append(_evaluation_result(entry, previous, output, manifest["primary_by_validation"], True))
                continue
        _, metadata = _inspect_run(entry["run_dir"], production=True)
        root = (PROJECT_ROOT / entry["config"]["data_root"]).resolve()
        if str(root) not in cache:
            # This is the sole final-test opening point, AFTER all preflight checks.
            _check_evaluation_pause(pause_path)
            cache[str(root)] = load_arrays(root, synthetic=False, include_test=True)
        train_images, train_labels, images, labels = cache[str(root)]
        if images is None or labels is None or len(images) != 10_000 or len(labels) != 10_000:
            raise ValueError("Final evaluation requires all 10,000 official test images.")
        split = _verify_data_binding(entry, metadata, train_images, train_labels, root)
        dataset = ImageDataset(images, labels, np.arange(len(labels)), split["mean"], split["std"])
        model, targets, probabilities, indices, seconds = _predict(entry, dataset, selected_device)
        if shared_positions is None:
            primary_predictions = probabilities.argmax(axis=1)
            shared_positions = np.concatenate((np.flatnonzero(primary_predictions == targets)[:3],
                                               np.flatnonzero(primary_predictions != targets)[:3]))
        result = save_evaluation_artifacts(output, targets, probabilities, CLASS_NAMES,
            image_indices=indices, images=images[indices], metadata={
                "split": "test", "diagnostic": False, "synthetic": False, "test_data_accessed": True,
                "data_source": metadata["data_source"], "manifest_path": str(path), "manifest_sha256": manifest_hash,
                "selection_rule": SELECTION_RULE, "primary_by_validation": manifest["primary_by_validation"],
                "is_primary": entry["run_id"] == manifest["primary_by_validation"], "run_id": entry["run_id"],
                "model": entry["model"], "seed": entry["seed"], "best_epoch": entry["best_epoch"],
                "frozen_val_accuracy": entry["val_accuracy"], "checkpoint_sha256": entry["checkpoint_sha256"],
                "training_source_sha256": entry["training_source_sha256"], "evaluation_source_sha256": evaluation_sha,
                "current_training_source_sha256": current_training_sha,
                "source_changed_since_training": current_training_sha != entry["training_source_sha256"],
                "source_hash_scope": SOURCE_HASH_SCOPE,
                "test_indices": indices.tolist(), "inference_precision": "float32; no autocast",
                "device": str(selected_device), "inference_seconds": seconds, "created_utc": utc_now(),
            })
        _explain(model, dataset, images, targets, probabilities, shared_positions, output, selected_device,
                 {"rule": "First three correct and first three incorrect examples of the validation-selected primary run; shared across models",
                  "selection_source_run": manifest["primary_by_validation"],
                  "primary_predictions": primary_predictions[shared_positions].tolist()})
        _mark_evaluation_complete(output, entry, result, manifest_hash)
        results.append(_evaluation_result(entry, result, output, manifest["primary_by_validation"], False))
        del model
    _check_evaluation_pause(pause_path)
    summary = {"manifest_path": str(path), "manifest_sha256": manifest_hash, "created_utc": utc_now(),
               "primary_by_validation": manifest["primary_by_validation"], "selection_rule": SELECTION_RULE,
               "evaluation_source_sha256": evaluation_sha, "current_training_source_sha256": current_training_sha,
               "source_hash_scope": SOURCE_HASH_SCOPE, "results": sorted(results, key=lambda item: item["run_id"]),
               "interpretation": "Primary model was chosen using validation only; test metrics are descriptive final results, not a new selection rule."}
    write_json(path.with_name(path.stem + "_evaluation.json"), summary)
    return summary
