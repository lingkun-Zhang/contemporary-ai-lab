"""Run a registered, post-freeze corruption study on official CIFAR-10.

Run from the project directory: python -m scripts.evaluate_input_robustness --help
Each model's complete predictions are cached independently of manifest membership.
"""
from __future__ import annotations

import argparse
import hashlib
import statistics
import time
from pathlib import Path

import numpy as np
import torch

from cifar_lab.common import PROJECT_ROOT, read_json, source_fingerprint, utc_now, write_json
from cifar_lab.data import ARCHIVE_MD5, digest_file, load_arrays
from cifar_lab.models import build_model
from cifar_lab.study import _canonical_hash, _checkpoint, _device, _validated_manifest, _verify_data_binding
from cifar_lab.trainer import run_lock

BATCH_SIZE = 128
SEED = 20261116
REPEATS = 3
BOOTSTRAP_DRAWS = 2000
OCCLUSION = (8, 12, 16)
GAUSSIAN = (0.025, 0.05, 0.10)
CONDITIONS = [("clean", 0, (0,))]
CONDITIONS += [("occlusion", width, tuple(range(REPEATS))) for width in OCCLUSION]
CONDITIONS += [("gaussian", sigma, tuple(range(REPEATS))) for sigma in GAUSSIAN]
VIEWS = [(kind, level, repeat) for kind, level, repeats in CONDITIONS for repeat in repeats]
CONTRASTS = [
    ("D−B", "B", "D", "Cutout", {"cutout_length"}),
    ("E−C", "C", "E", "Cutout", {"cutout_length"}),
    ("C−B", "B", "C", "SE", {"model"}),
    ("E−D", "D", "E", "SE", {"model"}),
    ("E−B", "B", "E", "SE + Cutout", {"model", "cutout_length"}),
]
SCHEMA = "cifar-lab-input-robustness-v1"


def _pause(path: Path | None) -> None:
    if path is not None and path.exists():
        raise InterruptedError(f"Robustness evaluation paused by {path}.")


def _design() -> dict:
    return {
        "schema": SCHEMA, "test_dataset": "official CIFAR-10 test_batch", "official_archive_md5": ARCHIVE_MD5,
        "test_samples": 10_000, "test_order": "official order, indices 0 through 9999; all views use all images",
        "batch_size": BATCH_SIZE, "precision": "FP32 model and inputs, autocast and CUDA TF32 disabled",
        "repeats": REPEATS, "perturbation_seed": SEED,
        "view_order": VIEWS,
        "rng": "NumPy PCG64 seeded by SeedSequence([perturbation_seed, family, repeat]); "
               "family 1 is occlusion, 2 is Gaussian; draw in sequential batches of 128",
        "occlusion": "Draw independent uniform row/column offsets in [0,1) per image. "
                     "Scale by (33 − side) and floor. Fill in-bounds square with training RGB means "
                     "(zero after normalization). Same uniform offsets for every side and model.",
        "gaussian": "Draw independent standard normals per image, pixel and channel. "
                    "Reuse the same field for all sigmas and models. Scale then add in RGB [0,1], clamp, and normalize.",
        "statistic": "Accuracy averages the three corruption repeats within image; clean accuracy measured once. "
                     "Drop is clean minus corrupted accuracy. Paired contrasts match original images and training seed.",
        "bootstrap": {"draws": BOOTSTRAP_DRAWS, "seed": SEED,
                      "method": "Percentile 95% paired bootstrap, resampling images with replacement. "
                                "Conditional on fitted weights and the sampled perturbations; no seed-level or simultaneous inference."},
        "comparisons": [{"contrast": name, "reference": low, "candidate": high, "factor": factor}
                        for name, low, high, factor, _ in CONTRASTS],
        "selection": "Supplemental post-freeze results are descriptive; the primary and clean test are unchanged.",
    }


def _rng(family: int, repeat: int) -> np.random.Generator:
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence([SEED, family, repeat])))


def _occlude(normalized: torch.Tensor, offsets: np.ndarray, width: int) -> torch.Tensor:
    top_left = torch.from_numpy(np.floor(offsets * (33 - width)).astype(np.int64))
    axis = torch.arange(32)
    y = axis - top_left[:, 0, None]
    x = axis - top_left[:, 1, None]
    mask = ((0 <= y) & (y < width))[:, :, None] & ((0 <= x) & (x < width))[:, None, :]
    return normalized.masked_fill(mask[:, None, :, :], 0.0)


def _corrupt_gaussian(raw: torch.Tensor, noise: np.ndarray, sigma: float,
                      mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    field = torch.from_numpy(noise).permute(0, 3, 1, 2)
    return ((raw + field * sigma).clamp_(0.0, 1.0) - mean) / std


def _predictions(model, images, mean, std, device, pause_path=None):
    mean = torch.as_tensor(mean, dtype=torch.float32).reshape(1, 3, 1, 1)
    std = torch.as_tensor(std, dtype=torch.float32).reshape(1, 3, 1, 1)
    predictions = torch.empty((len(VIEWS), len(images)), dtype=torch.uint8, device=device)
    lookup = {view: i for i, view in enumerate(VIEWS)}

    def record(kind, level, repeat, tensor):
        tensor = tensor.to(device)
        if device.type == "cuda":
            tensor = tensor.contiguous(memory_format=torch.channels_last)
        predictions[lookup[kind, level, repeat], start:stop] = model(tensor).argmax(1)

    with torch.inference_mode(), torch.autocast(device.type, enabled=False):
        for repeat in range(REPEATS):
            positions, noise_rng = _rng(1, repeat), _rng(2, repeat)
            for start in range(0, len(images), BATCH_SIZE):
                _pause(pause_path)
                stop = min(start + BATCH_SIZE, len(images))
                raw = torch.from_numpy(images[start:stop]).permute(0, 3, 1, 2).float().div_(255.0)
                normalized = (raw - mean) / std
                if repeat == 0:
                    record("clean", 0, 0, normalized)
                offsets = positions.random((len(raw), 2), dtype=np.float32)
                for side in OCCLUSION:
                    record("occlusion", side, repeat, _occlude(normalized, offsets, side))
                noise = noise_rng.standard_normal((len(raw), 32, 32, 3), dtype=np.float32)
                for sigma in GAUSSIAN:
                    record("gaussian", sigma, repeat, _corrupt_gaussian(raw, noise, sigma, mean, std))
    return predictions.cpu().numpy()


def _runtime(device, threads):
    torch.set_num_threads(threads)
    if device.type == "cuda":
        device = torch.device("cuda", device.index if device.index is not None else torch.cuda.current_device())
        # Set explicit IEEE behavior even on hosts that enable TF32 by default.
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    return device, {
        "device": str(device), "threads": threads, "torch": torch.__version__, "numpy": np.__version__,
        "cuda_build": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "cudnn": torch.backends.cudnn.version() if device.type == "cuda" else None,
        "autocast": False, "tf32": False,
        "memory_format": "channels_last" if device.type == "cuda" else "native",
    }


def _test_hash(images, labels):
    h = hashlib.sha256()
    for value in (images, labels):
        array = np.ascontiguousarray(value)
        h.update(str((array.shape, array.dtype.str)).encode("ascii"))
        h.update(memoryview(array).cast("B"))
    return h.hexdigest()


def _cache_key(entry, identity, dataset_sha):
    return _canonical_hash({
        "analysis": identity, "test_sha256": dataset_sha, "run_id": entry["run_id"],
        **{key: entry[key] for key in ("checkpoint_sha256", "split_content_sha256", "split_signature", "config_sha256")},
    })


def _cache_get(cache, key, labels):
    payload, tag = cache / f"{key}.npz", cache / f"{key}.json"
    if not payload.is_file() or not tag.is_file():
        return None
    info = read_json(tag)
    if info.get("key") != key or info.get("predictions_sha256") != digest_file(payload):
        raise ValueError(f"Corrupt prediction cache: {payload}")
    with np.load(payload, allow_pickle=False) as archive:
        predictions = archive["predictions"]
        if (predictions.dtype != np.uint8 or predictions.shape != (len(VIEWS), len(labels))
                or np.any(predictions >= 10) or not np.array_equal(archive["labels"], labels)
                or not np.array_equal(archive["image_indices"], np.arange(len(labels)))):
            raise ValueError(f"Invalid prediction cache arrays: {payload}")
    return predictions, info


def _cache_save(cache, key, predictions, labels, seconds, entry):
    payload = cache / f"{key}.npz"
    temp = payload.with_suffix(".npz.tmp")
    with temp.open("wb") as stream:
        np.savez_compressed(stream, predictions=predictions, labels=labels, image_indices=np.arange(len(labels)))
    temp.replace(payload)
    info = {"key": key, "run_id": entry["run_id"], "seconds": seconds,
            "predictions_sha256": digest_file(payload), "created_utc": utc_now()}
    write_json(cache / f"{key}.json", info)
    return predictions, info


def _group(entry):
    return str(entry["config"]["name"]).split("_", 1)[0]


def _original_clean_anchor(entry, labels, new_predictions):
    folder = Path(entry["run_dir"]) / "evaluation" / "test"
    marker_path = folder / "evaluation_complete.json"
    if not marker_path.is_file():
        return {"status": "no_completed_prior_clean_evaluation"}
    marker = read_json(marker_path)
    paths = {name: folder / name for name in ("metrics.json", "predictions.npz")}
    hashes = {name: digest_file(path) for name, path in paths.items()}
    metrics = read_json(paths["metrics.json"])
    meta = metrics.get("metadata", {})
    if (marker.get("run_id") != entry["run_id"] or meta.get("run_id") != entry["run_id"]
            or marker.get("checkpoint_sha256") != entry["checkpoint_sha256"]
            or meta.get("checkpoint_sha256") != entry["checkpoint_sha256"]
            or not marker.get("manifest_sha256") or marker["manifest_sha256"] != meta.get("manifest_sha256")
            or meta.get("test_data_accessed") is not True or meta.get("split") != "test"
            or any(marker.get("artifact_sha256", {}).get(name) != sha for name, sha in hashes.items())):
        raise ValueError(f"Prior clean evaluation failed checkpoint/artifact binding: {entry['run_id']}")
    with np.load(paths["predictions.npz"], allow_pickle=False) as saved:
        predictions = saved["y_pred"]
        if (not np.array_equal(saved["image_indices"], np.arange(len(labels)))
                or not np.array_equal(saved["y_true"], labels) or predictions.shape != labels.shape
                or predictions.dtype.kind not in "iu" or np.any(predictions < 0) or np.any(predictions >= 10)):
            raise ValueError(f"Prior clean evaluation failed official test-image alignment: {entry['run_id']}")
        accuracy = float(np.mean(predictions == labels))
        if abs(accuracy - metrics["accuracy"]) > 1e-12:
            raise ValueError(f"Prior clean evaluation has inconsistent clean accuracy: {entry['run_id']}")
        return {"status": "verified", "source_manifest_sha256": marker["manifest_sha256"],
                "predictions_sha256": hashes["predictions.npz"], "accuracy": accuracy,
                "different_top1_predictions": int(np.count_nonzero(predictions != new_predictions)),
                "new_minus_prior_accuracy": float(np.mean(new_predictions == labels) - accuracy)}


def _select_entries(entries, run_ids, groups):
    unknown_ids = set(run_ids) - {entry["run_id"] for entry in entries}
    unknown_groups = set(groups) - {_group(entry) for entry in entries}
    if unknown_ids or unknown_groups:
        raise ValueError(f"Unknown selection: run IDs {sorted(unknown_ids)}, groups {sorted(unknown_groups)}.")
    return [entry for entry in entries if (not run_ids and not groups)
            or entry["run_id"] in run_ids or _group(entry) in groups]


def _paired(values, divisor, token):
    # A multinomial draw over empirical value counts is exactly equivalent to
    # bootstrap sampling image scores with replacement; it avoids large index arrays.
    levels, counts = np.unique(values, return_counts=True)
    rng = np.random.default_rng(np.random.SeedSequence([SEED, token]))
    samples = rng.multinomial(len(values), counts / len(values), size=BOOTSTRAP_DRAWS)
    lower, upper = np.percentile((samples @ levels) / (len(values) * divisor), [2.5, 97.5])
    return {"estimate": float(values.mean() / divisor), "ci95": [float(lower), float(upper)]}


def _summarize(completed, labels):
    runs, scores, by_group_seed = [], {}, {}
    blocks = [slice(1 + j * REPEATS, 1 + (j + 1) * REPEATS) for j in range(len(CONDITIONS) - 1)]
    for entry, predictions, cache_info, *anchors in completed:
        run_id = entry["run_id"]
        correct = predictions == labels[None, :]
        clean = correct[0].astype(np.int16)
        sums = np.stack([correct[block].sum(0, dtype=np.int16) for block in blocks])
        scores[run_id] = clean, sums
        key = (_group(entry), entry["seed"])
        by_group_seed.setdefault(key, []).append(entry)
        accuracy = float(clean.mean())
        runs.append({
            "run_id": run_id, "group": key[0], "seed": key[1], "clean_accuracy": accuracy,
            "checkpoint_sha256": entry["checkpoint_sha256"], "prediction_cache": cache_info,
            "prior_clean_anchor": anchors[0] if anchors else None,
            "conditions": [
                {"family": family, "strength": strength, "accuracy": float(sums[i].mean() / REPEATS),
                 "clean_drop": float(accuracy - sums[i].mean() / REPEATS),
                 "repeat_accuracies": correct[block].mean(1).tolist()}
                for i, ((family, strength, _), block) in enumerate(zip(CONDITIONS[1:], blocks))
            ],
        })

    contrasts, skipped = [], []
    for name, low, high, factor, expected_differences in CONTRASTS:
        for seed in sorted({seed for group, seed in by_group_seed if group == low}
                           & {seed for group, seed in by_group_seed if group == high}):
            pair = by_group_seed[low, seed], by_group_seed[high, seed]
            if any(len(side) != 1 for side in pair):
                skipped.append({"contrast": name, "seed": seed, "reason": "ambiguous group/seed"})
                continue
            reference, candidate = pair[0][0], pair[1][0]
            cfg_a, cfg_b = reference["config"], candidate["config"]
            changed = {key for key in cfg_a.keys() | cfg_b.keys() if cfg_a.get(key) != cfg_b.get(key)}
            if changed - {"name", "output_root", "data_root"} != expected_differences:
                skipped.append({"contrast": name, "seed": seed, "reason": "unexpected training differences",
                                "different_keys": sorted(changed)})
                continue
            clean_a, corr_a = scores[reference["run_id"]]
            clean_b, corr_b = scores[candidate["run_id"]]
            clean_delta = clean_b - clean_a
            conditions = []
            for j, (family, strength, _) in enumerate(CONDITIONS[1:]):
                corr_delta = corr_b[j] - corr_a[j]
                token = int(_canonical_hash([name, seed, family, strength])[:8], 16)
                conditions.append({"family": family, "strength": strength,
                                   "corrupted_accuracy_delta": _paired(corr_delta, REPEATS, token),
                                   "drop_reduction": _paired(corr_delta - clean_delta * REPEATS, REPEATS, token)})
            contrasts.append({"contrast": name, "factor": factor, "seed": seed,
                              "reference": reference["run_id"], "candidate": candidate["run_id"],
                              "clean_accuracy_delta": float(clean_delta.mean()), "conditions": conditions})
    across_seeds = []
    for name, *_ in CONTRASTS:
        matching = [item for item in contrasts if item["contrast"] == name]
        if len(matching) < 2:
            continue
        for j, (family, strength, _) in enumerate(CONDITIONS[1:]):
            row = {"contrast": name, "seeds": [item["seed"] for item in matching],
                   "family": family, "strength": strength}
            for metric in ("corrupted_accuracy_delta", "drop_reduction"):
                values = [item["conditions"][j][metric]["estimate"] for item in matching]
                row[metric] = {"mean": statistics.mean(values), "sample_std": statistics.stdev(values)}
            across_seeds.append(row)
    return runs, contrasts, across_seeds, skipped


def _write_summary(directory, summary):
    def pp(value):
        return f"{100 * value:+.2f}"

    def ci(stat):
        return f"{pp(stat['estimate'])} [{pp(stat['ci95'][0])}, {pp(stat['ci95'][1])}]"

    write_json(directory / "summary.json", summary)
    lines = [
        "# CIFAR-10 冻结模型输入鲁棒性",
        "",
        f"冻结清单 SHA-256：{summary['manifest_sha256']}。评估覆盖 {len(summary['runs'])}/"
        f"{summary['expected_runs']} 个冻结模型，设备 {summary['runtime']['device']}，已登记状态见 protocol.json。",
        "官方测试集同样的 10,000 张图，遮挡和高斯噪声均重复 3 次且所有模型使用相同扰动。"
        "追加分析只用于描述鲁棒性，沿用原来的验证集选模。",
        "本实验采用同一套严格 FP32 设置重算干净准确率，原评估如采用不同的 GPU 数值设置可能有微小差异。",
        "",
        "条件结果为「准确率 %（相对干净输入下降 pp）」；下降为负表示准确率上升。",
        "",
        "| 训练运行 | 干净 % | 遮挡 8 | 遮挡 12 | 遮挡 16 | σ=.025 | σ=.05 | σ=.10 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for run in summary["runs"]:
        cells = [run["run_id"], f"{run['clean_accuracy'] * 100:.2f}"]
        cells += [f"{item['accuracy'] * 100:.2f} ({pp(item['clean_drop'])})" for item in run["conditions"]]
        lines.append("| " + " | ".join(cells) + " |")
    checked = [run for run in summary["runs"] if (run["prior_clean_anchor"] or {}).get("status") == "verified"]
    if checked:
        maximum = max(run["prior_clean_anchor"]["different_top1_predictions"] for run in checked)
        lines += ["", f"已核对 {len(checked)} 个运行的原干净测试预测文件。"
                  f"重新推理与原预测的差异最多为 {maximum}/10,000 张；两个结果的来源哈希及每个运行的差异见 summary.json。"]
    if summary["contrasts"]:
        lines += ["", "配对差及 95% 区间（百分点）。降幅减少为正表示候选模型丢失的准确率更少；"
                  "区间按图像重抽样，固定训练权重和实际扰动，不表示训练种子间的不确定性。未作多重比较校正。", "",
                  "| 对照 | 训练种子 | 条件 | 扰动准确率差 | 降幅减少 |",
                  "|---|---:|---|---:|---:|"]
        for result in summary["contrasts"]:
            for item in result["conditions"]:
                label = "遮挡" if item["family"] == "occlusion" else "σ"
                lines.append(f"| {result['contrast']}（{result['factor']}） | {result['seed']} | "
                             f"{label} {item['strength']} | {ci(item['corrupted_accuracy_delta'])} | "
                             f"{ci(item['drop_reduction'])} |")
    if summary["across_seeds"]:
        lines += ["", "同训练种子配对后，计算种子间均值 ± 样本标准差（百分点）。", "",
                  "| 对照 | 种子 | 条件 | 扰动准确率差 | 降幅减少 |",
                  "|---|---|---|---:|---:|"]
        for row in summary["across_seeds"]:
            label = "遮挡" if row["family"] == "occlusion" else "σ"
            cell = lambda key: f"{pp(row[key]['mean'])} ± {100 * row[key]['sample_std']:.2f}"
            lines.append(f"| {row['contrast']} | {', '.join(map(str, row['seeds']))} | {label} {row['strength']} | "
                         f"{cell('corrupted_accuracy_delta')} | {cell('drop_reduction')} |")
    temporary = directory / "summary.md.tmp"
    temporary.write_text("\n".join(lines) + "\n", encoding="utf-8")
    temporary.replace(directory / "summary.md")


def evaluate(manifest_path, output, device="auto", run_ids=(), groups=(), pause_path=None, threads=4):
    """Validate all frozen runs, then evaluate selected models or reuse their cache."""
    pause_path = Path(pause_path).resolve() if pause_path is not None else None
    _pause(pause_path)
    torch.set_num_threads(threads)
    manifest_path, manifest, manifest_sha = _validated_manifest(manifest_path)
    entries = manifest["runs"]
    selected = _select_entries(entries, run_ids, groups)
    output = Path(output).resolve()
    protected = [Path(entry["run_dir"]).resolve() for entry in entries] + [PROJECT_ROOT.parent / "sources"]
    if any(parent == output or parent in output.parents for parent in protected):
        raise ValueError("Choose a separate output directory outside every frozen run and sources.")
    roots = {(PROJECT_ROOT / entry["config"]["data_root"]).resolve() for entry in entries}
    split_seeds = {entry["config"]["split_seed"] for entry in entries}
    if len(roots) != 1 or len(split_seeds) != 1:
        raise ValueError("This paired study requires one official data directory and split seed.")
    root, split_seed = next(iter(roots)), next(iter(split_seeds))
    if (not (root / "cifar-10-python.tar.gz").is_file()
            or not (root / f"split_seed{split_seed}.npz").is_file()):
        raise FileNotFoundError("The verified archive and its existing official split cache are required.")
    _pause(pause_path)
    device, runtime = _runtime(_device(device), threads)
    design = _design()
    code_sha = {name: digest_file(PROJECT_ROOT / "cifar_lab" / name) for name in ("data.py", "models.py")}
    code_sha[Path(__file__).name] = digest_file(Path(__file__))
    identity = _canonical_hash({"design": design, "runtime": runtime, "evaluation_code_sha256": code_sha})
    directory = output / "analyses" / f"{manifest_sha[:16]}-{identity[:16]}"
    cache = output / "cache"
    output.mkdir(parents=True, exist_ok=True)
    with run_lock(output):
        directory.mkdir(parents=True, exist_ok=True)
        cache.mkdir(parents=True, exist_ok=True)
        protocol_path = directory / "protocol.json"
        registration = {"manifest_path": str(manifest_path), "manifest_sha256": manifest_sha,
                        "primary_by_validation": manifest["primary_by_validation"], "analysis_identity": identity,
                        "runtime": runtime, "evaluation_code_sha256": code_sha, **design}
        if not protocol_path.exists():
            write_json(protocol_path, {"registered_utc": utc_now(), "package_sha256": source_fingerprint(),
                                       **registration})
        else:
            prior = read_json(protocol_path)
            if _canonical_hash({name: prior.get(name) for name in registration}) != _canonical_hash(registration):
                raise ValueError("Inconsistent saved robustness protocol.")
        _pause(pause_path)
        train_images, train_labels, test_images, labels = load_arrays(root, synthetic=False, include_test=True)
        if (test_images is None or test_images.shape != (10_000, 32, 32, 3) or test_images.dtype != np.uint8
                or labels is None or labels.shape != (10_000,) or not np.array_equal(np.bincount(labels), [1_000] * 10)):
            raise ValueError("Expected all official test images and their ten balanced classes.")
        representative = entries[0]
        run_metadata = read_json(Path(representative["run_dir"]) / "run.json")
        split = _verify_data_binding(representative, run_metadata, train_images, train_labels, root)
        del train_images, train_labels
        dataset_sha = _test_hash(test_images, labels)
        keys = {entry["run_id"]: _cache_key(entry, identity, dataset_sha) for entry in entries}
        complete = {}
        for entry in entries:
            key = keys[entry["run_id"]]
            cached = _cache_get(cache, key, labels)
            if cached is not None:
                complete[entry["run_id"]] = entry, *cached, _original_clean_anchor(entry, labels, cached[0][0])

        def summarize():
            runs, contrasts, across_seeds, skipped = _summarize(list(complete.values()), labels)
            summary = {"manifest_sha256": manifest_sha, "analysis_identity": identity, "test_sha256": dataset_sha,
                       "expected_runs": len(entries), "missing_runs": [entry["run_id"] for entry in entries
                                                                      if entry["run_id"] not in complete],
                       "runtime": runtime, "runs": runs, "contrasts": contrasts,
                       "across_seeds": across_seeds, "skipped_contrasts": skipped}
            _write_summary(directory, summary)
            return summary

        for entry in selected:
            _pause(pause_path)
            run_id = entry["run_id"]
            if run_id in complete:
                print(f"Reused {run_id}", flush=True)
                continue
            print(f"Evaluating {run_id}: {len(VIEWS)} views × {len(labels)} images", flush=True)
            checkpoint = Path(entry["checkpoint_path"])
            if digest_file(checkpoint) != entry["checkpoint_sha256"]:
                raise ValueError(f"Checkpoint changed since preflight: {run_id}")
            model = build_model(entry["model"])
            model.load_state_dict(_checkpoint(checkpoint)["model"], strict=True)
            model = model.float().to(device).eval()
            if device.type == "cuda":
                model = model.to(memory_format=torch.channels_last)
            start = time.perf_counter()
            predictions = _predictions(model, test_images, split["mean"], split["std"], device, pause_path)
            del model
            cached = _cache_save(cache, keys[run_id], predictions, labels, time.perf_counter() - start, entry)
            complete[run_id] = entry, *cached, _original_clean_anchor(entry, labels, predictions[0])
            summarize()
        summary = summarize()
    return directory, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True, help="Explicit immutable frozen study manifest.")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "reports" / "supplementary" / "robustness")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda or cuda:N")
    parser.add_argument("--group", action="append", default=[], help="Training group (A–E), repeatable.")
    parser.add_argument("--run-id", action="append", default=[], help="Exact frozen run ID, repeatable.")
    parser.add_argument("--pause-path", type=Path, help="Optional marker checked before opening data and between batches.")
    parser.add_argument("--threads", type=int, choices=range(1, 33), default=4, metavar="1-32")
    args = parser.parse_args()
    try:
        directory, summary = evaluate(args.manifest, args.output, args.device, args.run_id, args.group,
                                      args.pause_path, args.threads)
    except InterruptedError as exc:
        print(exc, flush=True)
        return 130
    print(f"{len(summary['runs'])}/{summary['expected_runs']} finished; {directory / 'summary.md'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
