"""Time four inference policies from in-memory uint8 CPU images to CPU class IDs."""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch


@torch.inference_mode()
def benchmark(root, out):
    sys.path.insert(0, str(root))
    from cifar_lab.data import digest_file, load_arrays
    from cifar_lab.models import build_model
    from scripts.benchmark_inference import GpuProbe, configure_fp32

    device = torch.device("cuda:0")
    configure_fp32()
    # Dynamic subsets have many sizes. Avoid an autotuner search during serving.
    torch.backends.cudnn.benchmark = False
    torch.set_num_threads(1)
    probe = GpuProbe(device, None)
    before = probe.require_quiet(30)
    models, archives, hashes = [], [], {}
    for name in ("A_tinycnn_seed0", "E_se_resnet18_cutout_seed0"):
        run = root / "runs" / name
        marker = json.loads((run / "evaluation/test/evaluation_complete.json").read_text())
        hashes[name] = digest_file(run / "best.pt")
        assert hashes[name] == marker["checkpoint_sha256"]
        model = build_model(json.loads((run / "config.json").read_text())["model"])
        model.load_state_dict(torch.load(run / "best.pt", map_location="cpu", weights_only=True)["model"])
        models.append(model.eval().to(device))
        with np.load(run / "evaluation/test/predictions.npz") as data:
            assert np.array_equal(data["image_indices"], np.arange(10000))
            archives.append((data["y_pred"].copy(), data["probabilities"].max(1), data["y_true"].copy()))
    tiny, large = models
    with np.load(root / "runs/A_tinycnn_seed0/evaluation/val/predictions.npz") as data:
        threshold = float(np.sort(data["probabilities"].max(1))[1249])
    with np.load(root / "runs/A_tinycnn_seed0/split.npz") as split:
        mean, std = [torch.tensor(split[k], dtype=torch.float32, device=device).view(1,3,1,1)
                     for k in ("mean", "std")]
    _, _, images, labels = load_arrays(root / "data", include_test=True)
    assert all(np.array_equal(a[2], labels) for a in archives)
    rng = np.random.default_rng(20261201)
    ids = rng.choice(len(images), 1280, replace=False)
    # Caller already has raw RGB images in host memory. Conversion starts inside timer.
    raw = torch.from_numpy(np.ascontiguousarray(images[ids]))
    mask = archives[0][1][ids] <= threshold
    # Match calls in each 128-image block, then keep that same random assignment at batch 1.
    random_route = torch.from_numpy(np.concatenate([rng.permutation(b) for b in mask.reshape(-1,128)]))
    expected_a, expected_e = [a[0][ids] for a in archives]
    expected = {"tiny": expected_a, "large": expected_e,
                "confidence": np.where(mask,expected_e,expected_a),
                "random": np.where(random_route.numpy(),expected_e,expected_a)}
    def predict(mode, batch, assignment):
        x = batch.to(device).permute(0,3,1,2).contiguous().float().div_(255).sub_(mean).div_(std)
        if mode == "large":
            return large(x).argmax(1).cpu()
        logits = tiny(x)
        pred = logits.argmax(1)
        if mode != "tiny":
            chosen = (logits.softmax(1).amax(1) <= threshold if mode == "confidence"
                      else assignment.to(device))
            selected = torch.nonzero(chosen).flatten()
            if selected.numel():
                pred.index_copy_(0, selected, large(x.index_select(0, selected)).argmax(1))
        return pred.cpu()

    rows = []
    modes = list(expected)
    for batch_size in (1,128):
        for mode in modes:
            for start in range(0,256,batch_size):
                predict(mode, raw[start:start+batch_size], random_route[start:start+batch_size])
        for repeat in range(4):
            for mode in modes[repeat:] + modes[:repeat]:
                observed = []
                for start in range(256,len(raw),batch_size):
                    batch = raw[start:start+batch_size]
                    assignment = random_route[start:start+batch_size]
                    tic = time.perf_counter_ns()
                    pred = predict(mode, batch, assignment)
                    ms = (time.perf_counter_ns() - tic)/1e6
                    rows.append((batch_size,repeat,mode,start-256,ms))
                    observed.append(pred.numpy())
                if not np.array_equal(np.concatenate(observed),expected[mode][256:]):
                    raise ValueError(f"Archived and live decisions differ for {mode}, batch {batch_size}")
            print(f"batch {batch_size}, round {repeat+1}/4 complete",flush=True)
    after = probe.require_no_foreign_compute()
    summary = {}
    for mode in modes:
        one = [r[4] for r in rows if r[0]==1 and r[2]==mode]
        speeds = [1024*1000/sum(r[4] for r in rows if r[:3]==(128,rep,mode)) for rep in range(4)]
        summary[mode] = dict(p50_ms=float(np.median(one)),p95_ms=float(np.percentile(one,95)),
                             images_per_second=float(np.median(speeds)), rounds_ips=speeds)
    out.mkdir(parents=True, exist_ok=True)
    with (out/"timings.csv").open("w", newline="") as handle:
        w=csv.writer(handle); w.writerow(("batch","round","policy","offset","ms")); w.writerows(rows)
    result=dict(summary=summary, test_ids=ids[256:].tolist(), warmup_ids=ids[:256].tolist(),
                routed=int(mask[256:].sum()), threshold=threshold, checkpoint_sha256=hashes,
                torch_version=torch.__version__, gpu=probe.identification, before=before, after=after)
    (out/"timing_summary.json").write_text(json.dumps(result,indent=2),encoding="utf8")
    print(json.dumps(summary),flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    benchmark(args.root.resolve(),args.out)
