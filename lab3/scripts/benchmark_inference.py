"""Benchmark forward-only inference on verified frozen A/B/E checkpoints.

Run after training and evaluation, on a quiet CUDA GPU. The CPU-only MAC audit
does not report latency or throughput. Neither mode loads any dataset samples.
"""

from __future__ import annotations

import argparse
import csv
import os
import platform
import shutil
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from torch import nn

from cifar_lab.common import read_json, utc_now, write_json
from cifar_lab.data import digest_file
from cifar_lab.models import build_model, count_parameters
from cifar_lab.study import _canonical_hash, _checkpoint, _validated_manifest


DEFAULT_MANIFEST = ROOT / "runs" / "_research" / "final_study_manifest.json"
DEFAULT_OUTPUT = ROOT / "reports" / "supplementary" / "efficiency"
DEFAULT_RUNS = ("A_tinycnn_seed0", "B_resnet18_seed0", "E_se_resnet18_cutout_seed0")
GROUPS = ("A_tinycnn", "B_resnet18", "E_se_resnet18_cutout")
ORCHESTRATION_STATE = ROOT / "runs" / "_supplementary"
RESULT_SCHEMA = "cifar-lab-inference-efficiency-v1"
SUMMARY_FILES = frozenset({"summary.csv", "efficiency.md"})
TIMING_FILES = frozenset({"rounds.csv", "batch1_latency_samples.csv"})
MAC_SCOPE = (
    "Per 1×3×32×32 image. Conv2d: output elements × (in_channels/groups) × kernel height × kernel width; "
    "Linear: output elements × in_features. Includes projection shortcuts and SE's two 1×1 convolutions. "
    "One multiply-accumulate is one MAC (conventionally two FLOPs); bias, BatchNorm, activations, pooling, "
    "residual additions and SE's elementwise scaling are outside this MAC count."
)


@torch.inference_mode()
def count_macs(model: nn.Module) -> tuple[int, dict[str, int]]:
    """Count executed convolution and linear MACs using a CPU batch of size one."""
    counts: dict[str, int] = {}
    handles = []

    def counter(name):
        def hook(module, _inputs, output):
            if isinstance(module, nn.Conv2d):
                k_h, k_w = module.kernel_size
                per_output = (module.in_channels // module.groups) * k_h * k_w
            else:
                per_output = module.in_features
            counts[name] = counts.get(name, 0) + output.numel() * per_output
        return hook

    try:
        for name, module in model.named_modules():
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                handles.append(module.register_forward_hook(counter(name)))
        model(torch.zeros((1, 3, 32, 32), dtype=torch.float32))
    finally:
        for handle in handles:
            handle.remove()
    return sum(counts.values()), counts


def read_models(manifest_path: Path, run_ids: tuple[str, ...]):
    if len(set(run_ids)) != len(run_ids):
        raise ValueError("The selected run identifiers must be distinct.")
    path, manifest, manifest_hash = _validated_manifest(manifest_path)
    entries = {entry["run_id"]: entry for entry in manifest["runs"]}
    if any(run_id not in entries for run_id in run_ids):
        raise ValueError("Every benchmark run must occur in the original frozen manifest.")
    if tuple(entries[run_id]["config"]["name"] for run_id in run_ids) != GROUPS:
        raise ValueError("Benchmark runs must belong to groups A, B, and E, in that order.")
    models, records = {}, []
    models_source = ROOT / "cifar_lab" / "models.py"
    models_sha = digest_file(models_source)
    for run_id in run_ids:
        entry = entries[run_id]
        weight = Path(entry["checkpoint_path"])
        snapshot = Path(entry["run_dir"]) / "code_snapshot" / "models.py"
        if digest_file(snapshot) != models_sha:
            raise ValueError(f"Current model implementation disagrees with the frozen architecture: {run_id}")
        if digest_file(weight) != entry["checkpoint_sha256"]:
            raise ValueError(f"Frozen checkpoint changed: {run_id}")
        payload = _checkpoint(weight)
        model = build_model(entry["model"]).eval()
        model.load_state_dict(payload["model"], strict=True)
        if digest_file(weight) != entry["checkpoint_sha256"]:
            raise ValueError(f"Frozen checkpoint changed while reading: {run_id}")
        macs, breakdown = count_macs(model)
        models[run_id] = model
        records.append({
            "run_id": run_id, "model": entry["model"], "checkpoint_seed": entry["seed"],
            "checkpoint_epoch": entry["best_epoch"], "checkpoint_sha256": entry["checkpoint_sha256"],
            "params": count_parameters(model), "macs_per_image": macs, "macs_by_layer": breakdown,
        })
    if digest_file(path) != manifest_hash or digest_file(models_source) != models_sha:
        raise ValueError("Manifest or model implementation changed during verification.")
    return models, records, {"path": str(path), "sha256": manifest_hash, "models_source_sha256": models_sha}


class GpuProbe:
    """Sample GPU load before and after timing without warming the timed stream."""

    fields = ("index", "uuid", "name", "driver_version", "driver_model.current", "utilization.gpu", "memory.used",
              "temperature.gpu", "clocks.gr", "clocks.mem")

    def __init__(self, device: torch.device, smi_id: str | None):
        executable = shutil.which("nvidia-smi")
        if executable is None:
            raise RuntimeError("nvidia-smi is required to document a quiet CUDA device.")
        self.executable = executable
        self.device_properties = torch.cuda.get_device_properties(device)
        torch_uuid = getattr(self.device_properties, "uuid", None)
        rows = self.query(self.fields, "gpu", None)
        if smi_id is not None:
            selected = [row for row in rows if smi_id in (row["index"], row["uuid"])]
        elif torch_uuid is not None and str(torch_uuid):
            uuid = str(torch_uuid).lower().removeprefix("gpu-")
            selected = [row for row in rows if row["uuid"].lower().removeprefix("gpu-") == uuid]
        else:
            selected = [row for row in rows if row["name"] == self.device_properties.name]
        if len(selected) != 1:
            raise RuntimeError("Could not uniquely match CUDA to nvidia-smi. Specify the matching --smi-id.")
        if torch_uuid is not None and str(torch_uuid) and (
            selected[0]["uuid"].lower().removeprefix("gpu-") != str(torch_uuid).lower().removeprefix("gpu-")
        ):
            raise RuntimeError("--smi-id refers to a different GPU than --device.")
        if not torch_uuid and selected[0]["name"] != self.device_properties.name:
            raise RuntimeError("nvidia-smi GPU name does not match the selected PyTorch device.")
        self.identifier = selected[0]["uuid"]
        self.identification = selected[0]

    def query(self, fields, subject, gpu_id):
        args = [self.executable, f"--query-{subject}={','.join(fields)}", "--format=csv,noheader,nounits"]
        if gpu_id is not None:
            args += ["--id", gpu_id]
        result = subprocess.run(args, check=True, capture_output=True, text=True, timeout=15)
        return [dict(zip(fields, (text.strip() for text in row)))
                for row in csv.reader(result.stdout.splitlines(), skipinitialspace=True) if len(row) == len(fields)]

    def foreign_compute(self):
        # WDDM's CSV compute-apps list also includes mixed desktop contexts.
        # Use the process types from XML and record mixed contexts separately.
        mixed = set()
        try:
            if self.identification["driver_model.current"].upper() == "WDDM":
                command = [self.executable, "-q", "-x", "-i", self.identifier]
                output = subprocess.run(command, check=True, capture_output=True, timeout=15)
                gpu = ET.fromstring(output.stdout).find("gpu")
                if gpu is None or gpu.findtext("uuid") != self.identifier:
                    raise ValueError("Unexpected device in nvidia-smi XML.")
                pids = set()
                for process in gpu.findall("./processes/process_info"):
                    pid = process.findtext("pid", "").strip()
                    if not pid.isdigit():
                        continue
                    process_type = process.findtext("type", "").strip().upper()
                    if process_type in {"C+G", "G+C"}:
                        mixed.add(int(pid))
                    elif process_type != "G":
                        pids.add(int(pid))
                status = "wddm_typed_processes"
            else:
                rows = self.query(("gpu_uuid", "pid"), "compute-apps", None)
                pids = {int(row["pid"]) for row in rows if row["gpu_uuid"] == self.identifier and row["pid"].isdigit()}
                status = "reported_by_nvidia_smi"
        except (OSError, subprocess.SubprocessError, ET.ParseError, ValueError):
            return {"status": "unavailable", "foreign_pids": [], "wddm_mixed_pids": [],
                    "idle_orchestrator_parent_pid": None}
        foreign = pids - {os.getpid()}
        parent = os.getppid()
        excepted_parent = parent if parent in foreign and is_idle_orchestrator(parent) else None
        if excepted_parent is not None:
            foreign.remove(excepted_parent)
        return {"status": status, "foreign_pids": sorted(foreign), "wddm_mixed_pids": sorted(mixed - {os.getpid()}),
                "idle_orchestrator_parent_pid": excepted_parent}

    def require_no_foreign_compute(self):
        snapshot = self.foreign_compute()
        if snapshot["foreign_pids"]:
            raise RuntimeError(f"Other CUDA processes are active on the benchmark GPU: {snapshot['foreign_pids']}")
        return snapshot

    def require_quiet(self, max_util: int):
        attempts = []
        for attempt in range(1, 4):
            compute = self.require_no_foreign_compute()
            observations = []
            for i in range(3):
                if i:
                    time.sleep(1.0)
                rows = self.query(self.fields, "gpu", self.identifier)
                if len(rows) != 1 or not rows[0]["utilization.gpu"].isdigit():
                    raise RuntimeError("nvidia-smi did not return GPU utilization for the selected device.")
                observations.append({**rows[0], "utc": utc_now()})
            observed = [int(row["utilization.gpu"]) for row in observations]
            accepted = all(value <= max_util for value in observed)
            attempts.append({"window": attempt, "accepted": accepted, "samples": observations,
                             "compute_process_check": compute})
            if accepted:
                return attempts
            print(f"GPU idle window {attempt}/3 rejected: samples {observed}% above the {max_util}% limit.", flush=True)
            if attempt < 3:
                time.sleep(1.0)
        raise RuntimeError("GPU stayed busy across three idle windows; no timed comparison was published.")


def is_idle_orchestrator(parent):
    """Permit only an immediate supplementary parent after training has finished.

    The parent may retain a CUDA context from clean evaluation while synchronously
    waiting for this benchmark subprocess. Its exemption does not relax the
    measured utilization gate or allow other compute processes.
    """
    if parent <= 0:
        return False
    try:
        progress = read_json(ORCHESTRATION_STATE / "progress.json")
        queue = read_json(ORCHESTRATION_STATE / "training_progress.json")
    except (OSError, ValueError):
        return False
    return (
        isinstance(progress, dict) and isinstance(queue, dict)
        and progress.get("pid") == parent
        and progress.get("stage") == "inference_efficiency"
        and progress.get("status") == "running"
        and queue.get("status") == "completed"
        and "child_pid" in queue and queue["child_pid"] is None
        and queue.get("attached_pid") is None and queue.get("active_runs") == []
    )


def configure_fp32():
    """Disable TF32 and autocast; choose kernels equally for all tested models."""
    if hasattr(torch.backends, "fp32_precision"):
        torch.backends.fp32_precision = "ieee"
        torch.backends.cuda.matmul.fp32_precision = "ieee"
        torch.backends.cudnn.fp32_precision = "ieee"
    else:
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = False


@torch.inference_mode()
def time_round(model, inputs, stream, warmup, repeats):
    """Time one resident-input round on a private CUDA stream."""
    with torch.cuda.stream(stream):
        for _ in range(warmup):
            model(inputs)
    stream.synchronize()
    if len(inputs) == 1:
        starts = [torch.cuda.Event(enable_timing=True) for _ in range(repeats)]
        ends = [torch.cuda.Event(enable_timing=True) for _ in range(repeats)]
        with torch.cuda.stream(stream):
            # Initialize event handles away from the measured region.
            for start, end in zip(starts, ends):
                start.record(stream)
                end.record(stream)
        stream.synchronize()
        with torch.cuda.stream(stream):
            for start, end in zip(starts, ends):
                start.record(stream)
                model(inputs)
                end.record(stream)
        stream.synchronize()
        latencies = [start.elapsed_time(end) for start, end in zip(starts, ends)]
        return float(sum(latencies)), latencies
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    with torch.cuda.stream(stream):
        start.record(stream)
        end.record(stream)
    stream.synchronize()
    with torch.cuda.stream(stream):
        start.record(stream)
        for _ in range(repeats):
            model(inputs)
        end.record(stream)
    stream.synchronize()
    return float(start.elapsed_time(end)), []


def benchmark_cuda(models, device_name, smi_id, warmup, rounds, repeats, max_util):
    device = torch.device(device_name)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("Timed benchmarking requires CUDA; use --macs-only for CPU validation.")
    if device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    torch.cuda.set_device(device)
    gpu = GpuProbe(device, smi_id)
    before = gpu.require_quiet(max_util)
    configure_fp32()
    models = {key: model.to(device=device, dtype=torch.float32, memory_format=torch.channels_last)
              for key, model in models.items()}
    generator = torch.Generator(device="cpu").manual_seed(0)
    # Identical preallocated GPU input batches, with sample 0 shared across shapes.
    cpu = torch.randn((128, 3, 32, 32), generator=generator, dtype=torch.float32)
    inputs = {batch: cpu[:batch].to(device, memory_format=torch.channels_last) for batch in (1, 128)}
    stream = torch.cuda.Stream(device=device)
    torch.cuda.synchronize(device)
    keys = list(models)
    raw, round_rows = [], []
    spots = []
    started = time.monotonic()
    with torch.autocast(device_type="cuda", enabled=False):
        for r in range(rounds):
            spots.append({"round": r + 1, **gpu.require_no_foreign_compute()})
            # Cyclically rotate model order and alternate the batch order to reduce time-order bias.
            keys_rotated = keys[r % len(keys):] + keys[:r % len(keys)]
            batch_order = (1, 128) if r % 2 == 0 else (128, 1)
            print(f"CUDA FP32 round {r + 1}/{rounds}: {', '.join(keys_rotated)}, batches {batch_order}", flush=True)
            for batch in batch_order:
                for order, key in enumerate(keys_rotated, start=1):
                    elapsed, samples = time_round(models[key], inputs[batch], stream, warmup, repeats)
                    if not np.isfinite(elapsed) or elapsed <= 0 or any(
                        not np.isfinite(ms) or ms <= 0 for ms in samples
                    ):
                        raise RuntimeError("Invalid CUDA-event duration; no comparison was emitted.")
                    entry = {"run_id": key, "round": r + 1, "model_order": order, "batch_size": batch,
                             "forwards": repeats, "device_elapsed_ms": elapsed}
                    if batch == 1:
                        entry["latency_p50_ms"], entry["latency_p95_ms"] = map(float, np.percentile(samples, [50, 95]))
                        raw.extend({"run_id": key, "round": r + 1, "iteration": j, "latency_ms": ms}
                                   for j, ms in enumerate(samples, start=1))
                    else:
                        entry["images_per_second"] = batch * repeats * 1000.0 / elapsed
                    round_rows.append(entry)
    elapsed_wall = time.monotonic() - started
    torch.cuda.synchronize(device)
    time.sleep(2.0)  # Let the driver's trailing utilization window decay.
    after = gpu.require_quiet(max_util)
    for key in keys:
        values = [row["latency_ms"] for row in raw if row["run_id"] == key]
        rate = [row["images_per_second"] for row in round_rows if row["run_id"] == key and row["batch_size"] == 128]
        if len(values) != rounds * repeats or len(rate) != rounds:
            raise RuntimeError("Benchmark sample count does not match the protocol.")
    return raw, round_rows, {
        "device": str(device), "gpu": gpu.identification, "gpu_memory_bytes": gpu.device_properties.total_memory,
        "cuda_build": torch.version.cuda, "cudnn_version": torch.backends.cudnn.version(),
        "dtype": "FP32 IEEE; TF32 and autocast off", "memory_format": "channels_last",
        "cudnn_benchmark": True, "warmup_per_model_batch_round": warmup, "round_count": rounds,
        "forwards_per_round": repeats, "batches": [1, 128], "input_seed": 0,
        "latency_method": "CUDA event pair around each batch-1 forward, stream sync after each round; pooled p50/p95",
        "throughput_method": "CUDA event pair around each batch-128 round, stream sync after each round; median images/s across rounds",
        "timed_scope": "Forward only, eager model.eval() under inference_mode with preallocated GPU inputs; excludes transfers, preprocessing, model loading and metric computation",
        "idle_utilization_max_pct": max_util, "idle_windows_before": before, "idle_windows_after": after,
        "idle_window_rule": "Up to 3 windows, each with 3 utilization samples 1 s apart; every sample in an accepted window is at or below the threshold.",
        "foreign_compute_spot_checks": spots,
        "idle_orchestrator_exception": "Only the immediate supplementary parent, verified in the inference-efficiency stage with a completed, childless training queue, may retain an idle CUDA context. Its reported PID is recorded in each applicable check; the utilization gate still applies.",
        "load_limit": "GPU idle spot checks are not continuous. WDDM mixed graphics/compute contexts are recorded and assessed by the overall idle-utilization windows; process types cannot guarantee exclusive GPU use. Device stream timing is not end-to-end response time.",
        "timing_wall_seconds": elapsed_wall,
    }


def summarize(records, raw, round_rows):
    summaries = []
    for record in records:
        row = {key: value for key, value in record.items() if key != "macs_by_layer"}
        key = row["run_id"]
        times = [item["latency_ms"] for item in raw if item["run_id"] == key]
        rates = [item["images_per_second"] for item in round_rows if item["run_id"] == key and item["batch_size"] == 128]
        if times:
            row["batch1_p50_ms"], row["batch1_p95_ms"] = map(float, np.percentile(times, [50, 95]))
            row["batch1_sample_count"] = len(times)
        if rates:
            row["batch128_median_images_per_s"] = float(np.median(rates))
            row["batch128_min_images_per_s"] = float(min(rates))
            row["batch128_max_images_per_s"] = float(max(rates))
        summaries.append(row)
    return summaries


def csv_output(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    temporary = path.with_suffix(".csv.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def report_text(rows, metadata):
    timed = metadata["mode"] == "cuda_fp32"
    motion = metadata.get("timing", {})
    lines = ["# A/B/E 推理效率", "", f"冻结清单 SHA-256：`{metadata['manifest']['sha256']}`。",
             "代表模型由冻结清单中的运行 ID 指定；默认使用 A/B/E 的 seed 0。计时输入为固定随机张量，不读取数据集。", "",
             "| 模型 | 参数量 | MAC / 图 | batch 1 p50 / p95（ms） | batch 128 吞吐中位数（图/秒） |",
             "|---|---:|---:|---:|---:|"]
    for row in rows:
        latency = f"{row['batch1_p50_ms']:.3f} / {row['batch1_p95_ms']:.3f}" if timed else "未测"
        throughput = f"{row['batch128_median_images_per_s']:,.1f}" if timed else "未测"
        lines.append(f"| {row['run_id']} | {row['params']:,} | {row['macs_per_image']:,} | {latency} | {throughput} |")
    lines += ["", "**MAC 统计口径：** 对一张 3×32×32 图像，统计卷积和全连接层中的乘加次数，包含残差投影和 SE 中的两层 1×1 卷积。"
              "一次乘加计为 1 MAC。偏置、归一化、激活、池化、残差相加和 SE 逐元素缩放不计入；MAC 不代表全部推理开销。"]
    if timed:
        lines += ["", f"**计时：** {motion['gpu']['name']}，同一 CUDA 设备，FP32（关闭 TF32 和 AMP）。"
                  f"每个模型和 batch 在每轮先预热 {motion['warmup_per_model_batch_round']} 次；"
                  f"共 {motion['round_count']} 轮，每轮 {motion['forwards_per_round']} 次前向。",
                  "batch 1 汇总全部 CUDA Event 延迟的 p50/p95；batch 128 取每轮吞吐的中位数。"
                  "输入已在 GPU 上；计时排除数据加载、预处理和主机与 GPU 之间的传输。"
                  "计时前后抽查空闲利用率，轮间检查纯计算进程。WDDM 混合图形与计算进程单独记录，通过整卡利用率判断空闲。"
                  "结果适用于该设备和负载，不能代表端到端延迟。"]
    else:
        lines += ["", "本次仅在 CPU 核验冻结权重、参数与 MAC，未测量 GPU 性能。"]
    return "\n".join(lines) + "\n"


def completed_output(output, protocol, manifest_sha, script_sha):
    """Reuse only a complete, hash-verified result of the exact requested protocol."""
    marker = output / "benchmark.json"
    artifacts = SUMMARY_FILES | (TIMING_FILES if protocol["mode"] == "cuda_fp32" else frozenset())
    if not marker.is_file():
        if marker.exists() or any((output / name).exists() for name in SUMMARY_FILES | TIMING_FILES):
            raise ValueError(f"Incomplete benchmark artifacts exist at {output}; inspect or use a new destination.")
        return None
    previous = read_json(marker)
    if not isinstance(previous, dict) or previous.get("payload_sha256") != _canonical_hash(
        {key: value for key, value in previous.items() if key != "payload_sha256"}
    ):
        raise ValueError(f"Existing benchmark marker is malformed or changed: {marker}")
    manifest = previous.get("manifest")
    if (previous.get("schema") != RESULT_SCHEMA or previous.get("protocol") != protocol
            or previous.get("script_sha256") != script_sha or not isinstance(manifest, dict)
            or manifest.get("sha256") != manifest_sha):
        raise ValueError(f"Existing benchmark used a different manifest, script, or protocol: {output}")
    hashes = previous.get("artifact_sha256")
    if not isinstance(hashes, dict) or set(hashes) != artifacts:
        raise ValueError(f"Existing benchmark does not declare the complete artifact set: {output}")
    for name in sorted(artifacts):
        path = output / name
        if not path.is_file() or digest_file(path) != hashes[name]:
            raise ValueError(f"Existing benchmark artifact is missing or changed: {path}")
    weights = previous.get("weights")
    summary = previous.get("summary")
    if (not isinstance(weights, list) or not isinstance(summary, list)
            or not all(isinstance(row, dict) for row in weights + summary)
            or [row.get("run_id") for row in weights] != protocol["run_ids"]
            or [row.get("run_id") for row in summary] != protocol["run_ids"]
            or previous.get("mode") != protocol["mode"] or previous.get("test_data_accessed") is not False
            or isinstance(previous.get("timing"), dict) != (protocol["mode"] == "cuda_fp32")):
        raise ValueError(f"Existing benchmark metadata is incomplete: {output}")
    return previous


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--runs", nargs=3, default=DEFAULT_RUNS, metavar=("A", "B", "E"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--smi-id", help="Override nvidia-smi index or UUID for the same CUDA device.")
    parser.add_argument("--warmup", type=int, default=50, help="Warmup forwards per model, batch and round.")
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=150, help="Timed forwards per model, batch and round.")
    parser.add_argument("--idle-util-max", type=int, default=20, help="Maximum pre/post GPU utilization percentage.")
    parser.add_argument("--macs-only", action="store_true", help="CPU-only frozen-weights and parameter/MAC verification.")
    args = parser.parse_args(argv)
    if args.warmup < 1 or args.rounds < 1 or args.repeats < 1 or not 0 <= args.idle_util_max <= 100:
        parser.error("Warmup, rounds and repeats must be positive; idle utilization must be within 0–100%.")
    output = args.output.expanduser().resolve()
    if args.macs_only and output == DEFAULT_OUTPUT.resolve():
        parser.error("--macs-only requires a distinct --output to preserve the final efficiency report.")
    mode = "cpu_macs_only" if args.macs_only else "cuda_fp32"
    protocol = {
        "mode": mode, "run_ids": list(args.runs), "device_request": str(torch.device(args.device)),
        "smi_id": args.smi_id, "warmup": args.warmup, "rounds": args.rounds, "repeats": args.repeats,
        "idle_util_max": args.idle_util_max, "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "torch_version": str(torch.__version__),
    }
    script_sha = digest_file(Path(__file__))
    manifest_sha = digest_file(args.manifest.expanduser().resolve())
    reuse = completed_output(output, protocol, manifest_sha, script_sha)
    torch.set_num_threads(2)
    models, records, manifest = read_models(args.manifest, tuple(args.runs))
    if manifest["sha256"] != manifest_sha:
        raise ValueError("Manifest changed during benchmark preparation.")
    if reuse is not None:
        if reuse["weights"] != records or reuse["manifest"]["models_source_sha256"] != manifest["models_source_sha256"]:
            raise ValueError("Saved benchmark model details disagree with the frozen checkpoint audit.")
        print(f"Reusing verified completed benchmark: {output}", flush=True)
        return
    raw, rounds, timing = [], [], None
    if not args.macs_only:
        raw, rounds, timing = benchmark_cuda(models, args.device, args.smi_id, args.warmup, args.rounds, args.repeats,
                                              args.idle_util_max)
    rows = summarize(records, raw, rounds)
    metadata = {
        "schema": RESULT_SCHEMA, "created_utc": utc_now(), "mode": mode, "test_data_accessed": False,
        "protocol": protocol, "manifest": manifest, "script_sha256": script_sha, "weights": records,
        "mac_scope": MAC_SCOPE, "python": platform.python_version(), "platform": platform.platform(),
        "torch": str(torch.__version__), "numpy": np.__version__, "timing": timing, "summary": rows,
    }
    output.mkdir(parents=True, exist_ok=True)
    csv_output(output / "summary.csv", rows)
    if timing is not None:
        csv_output(output / "batch1_latency_samples.csv", raw)
        csv_output(output / "rounds.csv", rounds)
    (output / "efficiency.md").write_text(report_text(rows, metadata), encoding="utf-8")
    artifacts = SUMMARY_FILES | (TIMING_FILES if timing is not None else frozenset())
    metadata["artifact_sha256"] = {name: digest_file(output / name) for name in sorted(artifacts)}
    metadata["payload_sha256"] = _canonical_hash(metadata)
    write_json(output / "benchmark.json", metadata)  # Published last as the completion marker.
    print(f"Saved benchmark to {output}", flush=True)


if __name__ == "__main__":
    main()
