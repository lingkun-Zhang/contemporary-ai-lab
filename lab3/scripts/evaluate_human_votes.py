"""CPU-only CIFAR-10H audit of already frozen CIFAR-10 predictions.

No downloads, model loading, inference, training, threshold selection, or relabeling.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import pickle
import sys
import tarfile
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np

SOURCE = "https://raw.githubusercontent.com/jcpeterson/cifar-10h/master/data/cifar10h-counts.npy"
AUTHOR = "https://github.com/jcpeterson/cifar-10h"
LICENSE = "CC BY-NC-SA 4.0; see the authors' LICENSE.txt"
N, C = 10000, 10
CLASSES = ("airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck")
PREFIX = {"B": "B_resnet18", "C": "C_se_resnet18", "D": "D_resnet18_cutout", "E": "E_se_resnet18_cutout"}
PAIRS = (("D", "B", "primary"), ("E", "C", "secondary"))
BINS = ("all", "support_le_70", "support_gt_70_lt_90", "support_ge_90")
METRICS = ("high_confidence_error", "official_accuracy", "expected_human_agreement")
BOOTSTRAP_REPS, RNG_SEED = 10000, 20261127
ARCHIVE_MD5 = "c58f30108f718f92721af3b95e74349a"


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path, algorithm="sha256"):
    result = hashlib.new(algorithm)
    with Path(path).open("rb") as stream:
        for part in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(part)
    return result.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def atomic_json(path, value):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def protocol(args, manifest_paths):
    """All analytical rules are fixed before opening the human-vote file."""
    return {
        "schema": "cifar10h-frozen-error-audit-v1", "source_url": args.source_url,
        "source_repository": AUTHOR, "license": LICENSE, "counts_sha256": args.counts_sha256,
        "manifests": [{"name": p.name, "sha256": digest(p)} for p in manifest_paths],
        "model_groups": PREFIX, "seeds": [0, 1, 2],
        "contrasts": [{"candidate": g, "baseline": h, "role": role} for g, h, role in PAIRS],
        "high_confidence": "maximum archived model probability >= 0.90 (not rounded)",
        "support": "human votes for the official label / all human votes for that image",
        "support_bins": {"support_le_70": "s <= 0.70", "support_gt_70_lt_90": "0.70 < s < 0.90",
                         "support_ge_90": "s >= 0.90"},
        "support_edge_computation": "Compare 100*official_votes to 70*total or 90*total using integers",
        "vote_validation": {"shape": [N, C], "finite": True, "nonnegative_integral": True,
                            "per_image_total_range": [40, 80], "mean_total_range": [45, 60]},
        "primary_rate": "high-confidence official-label errors / ALL images in the support bin",
        "additional_rates": ["errors / all images in the bin",
                             "high-confidence official-label errors / high-confidence predictions in the bin",
                             "expected human agreement = mean human vote fraction of the model's predicted class"],
        "transitions": "Official-label both-correct, corrected, new-error, persistent-error; "
                       "high-confidence-error removed/introduced/persistent counted separately",
        "bootstrap": {"repeats": BOOTSTRAP_REPS, "seed": RNG_SEED, "unit": "image within each fixed support bin",
                      "pairing": "same resampled image across both models and all three fixed seeds",
                      "method": "percentile empirical bootstrap; exact multinomial compression of image scores",
                      "scope": "three fixed model pairs; does not cover new training runs or annotator sampling"},
        "case": {"image_index": 58, "indexing": "zero-based official CIFAR-10 test index",
                 "selection": "previously discussed E seed0 high-confidence deer-to-dog error; fixed before votes",
                 "classification": "Use fixed support bin, prediction vote support, and human plurality; do not relabel"},
        "limits": "Post-hoc error audit on previously used test images. Human disagreement is not proof of "
                  "a wrong dataset label. No changes to models, thresholds, or official accuracy. "
                  "No individual annotator rows or full vote arrays are redistributed; only aggregate analysis.",
    }


def record_protocol(output, rules):
    output.mkdir(parents=True, exist_ok=True)
    path = output / "protocol.json"
    if path.exists():
        require(read_json(path)["rules"] == rules, "Existing human-audit protocol differs; choose a separate output")
    else:
        atomic_json(path, {"registered_utc": utc_now(), "rules": rules})
    if not (output / "protocol.md").exists():
        lines = ["# CIFAR-10H 错误审计：预先固定的规则", "",
                 "本文件在本次程序读取人类票数之前登记。", "",
                 "- 主要对照 D−B，次要对照 E−C；均固定 seed 0/1/2。",
                 "- 高置信度为未舍入模型最大概率 ≥0.90。",
                 "- 按官方标签的人类票数支持度分组：≤0.70、(0.70, 0.90)、≥0.90；整数比较边界。",
                 "- 主率分母是每组的全部图像；高置信预测中的条件错误率另列，不能混用。",
                 "- 预期人类一致率是预测类别收到的人类票数比例的图像均值。",
                 "- 同图配对图像 bootstrap 10,000 次，固定三个种子的权重，种子为 20261127。",
                 "- 已有 #58（从零开始）鹿→狗案例只作事前指定例子，不据它选择分组。",
                 "- 不训练、不重新推理、不调参、不重标注。完整规则与文件摘要见 protocol.json。", "",
                 f"来源：[作者仓库]({AUTHOR})；{LICENSE}。"]
        (output / "protocol.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def load_votes(path, expected):
    require(digest(path) == expected, "Human counts SHA-256 differs from the supplied author-file checksum")
    counts = np.load(path, allow_pickle=False)
    require(counts.shape == (N, C) and counts.dtype.kind in "iuf" and np.isfinite(counts).all()
            and np.all(counts >= 0) and np.all(counts == np.floor(counts)) and np.all(counts <= 80),
            "Expected nonnegative integral 10000×10 author counts, not normalized probabilities")
    counts = counts.astype(np.int64)
    totals = counts.sum(axis=1)
    require(np.all((totals >= 40) & (totals <= 80)) and 45 <= totals.mean() <= 60,
            "Annotation counts are inconsistent with the prespecified ~50 votes per image")
    return counts, totals


def official_labels(root):
    """Read known labels only from the existing checksum-verified official tar."""
    archive = root / "data/cifar-10-python.tar.gz"
    require(archive.is_file() and digest(archive, "md5") == ARCHIVE_MD5,
            "Existing official CIFAR-10 archive must match its original MD5; this script never downloads")
    with tarfile.open(archive, "r:gz") as stream:
        member = stream.extractfile("cifar-10-batches-py/test_batch")
        require(member is not None, "Missing official test_batch")
        # This particular pickle is trusted only after the official tar MD5 gate.
        item = pickle.load(member, encoding="bytes")
    y = np.asarray(item[b"labels"], dtype=np.int64)
    require(y.shape == (N,) and np.all(np.bincount(y, minlength=C) == 1000), "Malformed official test labels")
    return y, {"archive_md5": ARCHIVE_MD5, "labels_sha256_int64_le":
               hashlib.sha256(y.astype("<i8").tobytes()).hexdigest()}


def load_frozen(root, manifests, official):
    # This utility resolves archives relative to its project root, preserving
    # original manifest bytes even though their historical absolute paths differ.
    sys.path.insert(0, str(root))
    from scripts import analyze_paired_predictions as archive
    require(archive.ROOT.resolve() == root, "Imported the wrong prediction archive utility")
    entries = archive.frozen_entries(manifests)
    runs, sources = {}, []
    for group, prefix in PREFIX.items():
        for seed in range(3):
            run = f"{prefix}_seed{seed}"
            y, pred, confidence, identity = archive.load_prediction(run, seed, entries)
            require(np.array_equal(y, official), f"Prediction image order/labels differ from official test order: {run}")
            runs[group, seed] = {"run_id": run, "pred": pred.astype(np.int64), "confidence": confidence}
            sources.append(identity)
    return runs, sources


def support_masks(counts, totals, labels):
    official = counts[np.arange(len(labels)), labels]
    low, high = 100 * official <= 70 * totals, 100 * official >= 90 * totals
    middle = ~low & ~high
    return {"all": np.ones(len(labels), dtype=bool), BINS[1]: low, BINS[2]: middle, BINS[3]: high}


def score_runs(runs, counts, totals, labels):
    values = {}
    for key, run in runs.items():
        correct = run["pred"] == labels
        confident = run["confidence"] >= 0.90
        values[key] = {
            "official_accuracy": correct.astype(np.float64),
            "high_confidence_error": (~correct & confident).astype(np.float64),
            "expected_human_agreement": counts[np.arange(len(labels)), run["pred"]] / totals,
            "confident": confident, "correct": correct,
        }
    return values


def paired_ci(scores, rng):
    """An exact empirical image bootstrap using unique scalar image contributions."""
    values, counts = np.unique(np.asarray(scores, dtype=np.float64), return_counts=True)
    if len(values) == 1:
        return [float(values[0] * 100)] * 2
    draws = np.empty(BOOTSTRAP_REPS)
    probability = counts / counts.sum()
    for start in range(0, BOOTSTRAP_REPS, 200):
        draws[start:start + 200] = (rng.multinomial(counts.sum(), probability,
                                                   size=min(200, BOOTSTRAP_REPS-start)) @ values
                                    / counts.sum() * 100)
    return np.quantile(draws, [0.025, 0.975]).tolist()


def calculate(runs, counts, totals, labels):
    masks = support_masks(counts, totals, labels)
    scores = score_runs(runs, counts, totals, labels)
    per_run, aggregates, contrasts, transitions = [], [], [], []
    for group in PREFIX:
        for bin_name, mask in masks.items():
            n = int(mask.sum())
            for seed in range(3):
                data = scores[group, seed]
                hce = int(data["high_confidence_error"][mask].sum())
                n_conf = int(data["confident"][mask].sum())
                per_run.append({"group": group, "seed": seed, "run_id": runs[group, seed]["run_id"],
                                "support_bin": bin_name, "images": n,
                                "errors": int((~data["correct"][mask]).sum()), "confident_predictions": n_conf,
                                "high_confidence_errors": hce,
                                "high_confidence_error_per_all_pct": 100*hce/n if n else None,
                                "high_confidence_error_per_confident_pct": 100*hce/n_conf if n_conf else None,
                                "official_accuracy_pct": float(100*data["official_accuracy"][mask].mean()) if n else None,
                                "expected_human_agreement_pct": float(100*data["expected_human_agreement"][mask].mean()) if n else None})
            for metric in METRICS:
                rates = np.array([100*scores[group, seed][metric][mask].mean() for seed in range(3)]) if n else None
                aggregates.append({"group": group, "support_bin": bin_name, "metric": metric, "images": n,
                                   "mean_pct": float(rates.mean()) if n else None,
                                   "seed_sd_pp": float(rates.std(ddof=1)) if n else None})
    rng = np.random.default_rng(RNG_SEED)
    for candidate, baseline, role in PAIRS:
        for bin_name, mask in masks.items():
            n = int(mask.sum())
            for seed in range(3):
                a, b = scores[candidate, seed], scores[baseline, seed]
                ca, cb = a["correct"][mask], b["correct"][mask]
                ha, hb = a["high_confidence_error"][mask].astype(bool), b["high_confidence_error"][mask].astype(bool)
                transitions.append({"contrast": f"{candidate}-{baseline}", "role": role, "seed": seed,
                                    "support_bin": bin_name, "images": n,
                                    "both_correct": int((ca & cb).sum()), "corrected": int((ca & ~cb).sum()),
                                    "new_error": int((~ca & cb).sum()), "persistent_error": int((~ca & ~cb).sum()),
                                    "high_confidence_error_removed": int((~ha & hb).sum()),
                                    "high_confidence_error_introduced": int((ha & ~hb).sum()),
                                    "high_confidence_error_persistent": int((ha & hb).sum())})
            for metric in METRICS:
                paired = np.stack([scores[candidate, seed][metric][mask] - scores[baseline, seed][metric][mask]
                                   for seed in range(3)])
                by_seed = 100 * paired.mean(axis=1) if n else None
                ci = paired_ci(paired.mean(axis=0), rng) if n else [None, None]
                contrasts.append({"contrast": f"{candidate}-{baseline}", "role": role, "support_bin": bin_name,
                                  "metric": metric, "images": n, "mean_pp": float(by_seed.mean()) if n else None,
                                  "seed_sd_pp": float(by_seed.std(ddof=1)) if n else None,
                                  "seed0_pp": float(by_seed[0]) if n else None,
                                  "seed1_pp": float(by_seed[1]) if n else None,
                                  "seed2_pp": float(by_seed[2]) if n else None,
                                  "image_ci95_lower_pp": ci[0], "image_ci95_upper_pp": ci[1]})
    return per_run, aggregates, contrasts, transitions, masks


def case58(runs, counts, totals, labels, masks):
    index = 58
    require(labels[index] == 4, "Prespecified #58 is not the official deer index")
    total = int(totals[index])
    official_support = float(counts[index, 4] / total)
    bin_name = next(name for name in BINS[1:] if masks[name][index])
    plurality = "/".join(CLASSES[i] for i in np.flatnonzero(counts[index] == counts[index].max()))
    rows = []
    for (group, seed), run in runs.items():
        pred, confidence = int(run["pred"][index]), float(run["confidence"][index])
        predicted_support = float(counts[index, pred] / total)
        high_error = pred != labels[index] and confidence >= .90
        category = "officially_correct" if pred == 4 else "official_label_error"
        if high_error:
            if bin_name == "support_ge_90":
                category = "high_confidence_error_with_strong_human_support_for_official_label"
            elif bin_name == "support_le_70":
                category = ("high_confidence_error_on_low_support_image_with_more_votes_for_prediction"
                            if predicted_support > official_support else "high_confidence_error_on_low_support_image")
            else:
                category = "high_confidence_error_on_intermediate_support_image"
        rows.append({"run_id": run["run_id"], "group": group, "seed": seed, "image_index": index,
                     "official_label": "deer", "predicted_label": CLASSES[pred], "confidence": confidence,
                     "high_confidence_error": high_error, "official_label_vote_support": official_support,
                     "prediction_vote_support": predicted_support, "support_bin": bin_name,
                     "human_plurality": plurality, "annotations": total, "audit_category": category})
    return rows


def draw_chart(output, aggregates, contrasts):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (left, right) = plt.subplots(1, 2, figsize=(11.8, 4.1), constrained_layout=True)
    names = ("<=70%", "(70%,90%)", ">=90%")
    for index, group in enumerate(PREFIX):
        selected = [next(r for r in aggregates if r["group"] == group and r["support_bin"] == b
                         and r["metric"] == "high_confidence_error") for b in BINS[1:]]
        left.bar(np.arange(3)+(index-1.5)*.18, [r["mean_pct"] or 0 for r in selected], width=.18,
                 yerr=[r["seed_sd_pp"] or 0 for r in selected], capsize=2, label=group)
    left.set(xticks=range(3), xticklabels=names, xlabel="Human support for official label",
             ylabel="High-confidence errors / all bin images (%)", title="A  |  Three seeds: mean and sample SD")
    left.legend(ncol=4, frameon=False)
    labels = []
    for index, row in enumerate(r for r in contrasts if r["metric"] == "high_confidence_error" and r["images"]):
        label = f"{row['contrast']} : {row['support_bin'].replace('support_', '')}"
        labels.append(label)
        right.plot([row["image_ci95_lower_pp"], row["image_ci95_upper_pp"]], [index, index], color="#466d96")
        right.scatter(row["mean_pp"], index, color="#466d96", s=24)
    right.axvline(0, color="gray", linestyle="--", linewidth=1)
    right.set(yticks=range(len(labels)), yticklabels=labels, xlabel="HCE rate difference (pp; left = fewer)",
              title="B  |  Paired images, fixed three model pairs")
    fig.savefig(output / "overview.png", dpi=180)
    plt.close(fig)


def readable(output, summary, aggregates, contrasts, case):
    lines = ["# CIFAR-10H：人类票数与高置信错误审计", "",
             "本分析只读取已冻结模型的历史预测，不训练、重标注或改变官方准确率。"
             "人类票数是对同一批测试图像的补充描述，属于事后错误审计，不是新的独立测试。", "",
             "## 指标口径", "",
             "高置信度为最大预测概率 ≥0.90。支持度指人类选择官方标签的票数比例。"
             "分组为 ≤0.70、(0.70,0.90)、≥0.90；边界用整数票数比较。"
             "下表高置信错误率的分母是该组全部图像。per_run_bins.csv 另列高置信预测中的条件错误率。", "",
             "预期人类一致率为模型预测类别在人类投票中的比例的图像平均值；"
             "它不是模型的概率校准分数，也不意味着人类投票就是客观真值。", "",
             "## 高置信错误率（%）", "",
             "| 官方标签支持度 | 图像数 | B | C | D | E |", "|---|---:|---:|---:|---:|---:|"]
    for name in BINS:
        rows = [next(r for r in aggregates if r["support_bin"] == name and r["group"] == group
                     and r["metric"] == "high_confidence_error") for group in PREFIX]
        values = [f"{r['mean_pct']:.3f} ± {r['seed_sd_pp']:.3f}" if r["images"] else "无样本" for r in rows]
        lines.append("| " + " | ".join([name, str(rows[0]["images"])] + values) + " |")
    lines += ["", "## 预先指定的配对比较", "",
              "D−B 为主要比较；E−C 为次要比较。高置信错误率差值越小越好，"
              "准确率和预期人类一致率差值越大越好。SD 来自三个训练种子；"
              "95% 区间固定权重，对同图进行 10,000 次配对重采样，不能替代跨训练波动。", "",
              "| 对照 | 支持度 | 指标 | 差值均值 ± SD（百分点） | 图像 bootstrap 95% 区间 |",
              "|---|---|---|---:|---:|"]
    for row in contrasts:
        if not row["images"]:
            continue
        lines.append(f"| {row['contrast']} | {row['support_bin']} | {row['metric']} | "
                     f"{row['mean_pp']:+.3f} ± {row['seed_sd_pp']:.3f} | "
                     f"[{row['image_ci95_lower_pp']:+.3f}, {row['image_ci95_upper_pp']:+.3f}] |")
    focus = next(r for r in case if r["group"] == "E" and r["seed"] == 0)
    lines += ["", "## 事前指定的 #58 鹿案例", "",
              f"从零开始的官方测试索引 58，官方类别为鹿。E seed0 预测 {focus['predicted_label']}，"
              f"概率 {100*focus['confidence']:.2f}%。该图共有 {focus['annotations']} 个人类标签；"
              f"支持鹿的比例为 {100*focus['official_label_vote_support']:.2f}%，"
              f"支持模型预测类别的比例为 {100*focus['prediction_vote_support']:.2f}%；"
              f"人类最多票类别为 {focus['human_plurality']}。", "",
              f"按固定规则分类为：`{focus['audit_category']}`。"
              "这描述该错误与人类意见的关系；无论票数如何，原官方指标和错误身份都保留。"
              "十二个模型对此图的结果见 case58.csv。", "",
              "## 核验与限制", "",
              "- 已将十二份归档的完整图像索引/标签与通过官方 MD5 校验的 test_batch 顺序逐项核对。"
              "作者声明票数矩阵沿用同一顺序；仅凭无图像 ID 的矩阵无法独立证明其每行未被重排。",
              "- 高置信错误减少可能来自预测改正，也可能来自概率降到 0.90 以下；两种转移分别存档。",
              "- 人类票数来自有限标注者，分析未对标注者重采样。多项分组结果为描述性，未作多重比较校正。",
              f"- 来源：[CIFAR-10H 作者仓库]({AUTHOR})；{LICENSE}。票数 SHA-256 为 "
              f"`{summary['source']['counts_sha256']}`。报告只提供汇总，不附完整票数或个人标注记录。", "",
              "![高置信错误分组与配对差值](overview.png)"]
    (output / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--counts", type=Path, required=True)
    parser.add_argument("--counts-sha256", required=True)
    parser.add_argument("--source-url", default=SOURCE)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    root = args.project.resolve()
    output = (args.output or root / "reports/supplementary/human_votes").resolve()
    require(len(args.counts_sha256) == 64 and all(c in "0123456789abcdef" for c in args.counts_sha256),
            "Supply the exact lowercase SHA-256 of the author counts file")
    manifests = [root / "runs/_research/final_study_manifest.json",
                 root / "runs/_supplementary/additional_clean_manifest.json"]
    rules = protocol(args, manifests)
    record_protocol(output, rules)  # Before opening human counts or archived predictions.
    counts, totals = load_votes(args.counts, args.counts_sha256)
    labels, official_identity = official_labels(root)
    runs, sources = load_frozen(root, manifests, labels)
    complete = output / "complete.json"
    if complete.exists():
        previous = read_json(complete)
        require(previous["rules"] == rules, "Completed output uses a different protocol")
        for name, expected in previous["sha256"].items():
            require(digest(output / name) == expected, f"Completed audit artifact changed: {name}")
        print(f"Reused verified completed human-vote audit: {output}", flush=True)
        return
    print("Verified author counts, official test labels, and all twelve frozen prediction archives.", flush=True)
    per_run, aggregates, contrasts, transitions, masks = calculate(runs, counts, totals, labels)
    case = case58(runs, counts, totals, labels, masks)
    summary = {"schema": rules["schema"], "created_utc": utc_now(), "rules": rules,
               "source": {"source_url": args.source_url, "counts_sha256": args.counts_sha256, "license": LICENSE,
                          "total_annotations": int(totals.sum()), "annotations_min": int(totals.min()),
                          "annotations_max": int(totals.max()), "annotations_mean": float(totals.mean()),
                          **official_identity}, "prediction_sources": sources,
               "human_official_plurality_agreement": float((counts.argmax(axis=1) == labels).mean()),
               "support_bin_sizes": {name: int(mask.sum()) for name, mask in masks.items()},
               "aggregates": aggregates, "contrasts": contrasts, "case58": case}
    atomic_json(output / "summary.json", summary)
    write_csv(output / "per_run_bins.csv", per_run)
    write_csv(output / "aggregate_rates.csv", aggregates)
    write_csv(output / "paired_contrasts.csv", contrasts)
    write_csv(output / "error_transitions.csv", transitions)
    write_csv(output / "case58.csv", case)
    draw_chart(output, aggregates, contrasts)
    readable(output, summary, aggregates, contrasts, case)
    artifacts = ("protocol.json", "protocol.md", "summary.json", "summary.md", "per_run_bins.csv",
                 "aggregate_rates.csv", "paired_contrasts.csv", "error_transitions.csv", "case58.csv", "overview.png")
    atomic_json(complete, {"rules": rules, "completed_utc": utc_now(),
                           "sha256": {name: digest(output / name) for name in artifacts}})
    print(f"Completed CPU human-vote audit: {output}", flush=True)
    for row in contrasts:
        if row["support_bin"] == "all" and row["metric"] == "high_confidence_error":
            print(f"{row['contrast']} HCE/all: {row['mean_pp']:+.4f} pp "
                  f"[{row['image_ci95_lower_pp']:+.4f}, {row['image_ci95_upper_pp']:+.4f}]", flush=True)


if __name__ == "__main__":
    main()
