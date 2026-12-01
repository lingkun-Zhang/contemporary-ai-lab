"""Compare complete frozen test predictions without loading any images or models."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import re

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = ROOT / 'runs/_research/final_study_manifest.json'
DEFAULT_OUT = ROOT / 'reports/supplementary/paired'
N_TEST = 10_000
CLASSES = ('airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck')
OUTCOMES = ('both_correct', 'corrected', 'new_error', 'persistent_error')


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def frozen_entries(paths):
    result = {}
    for path in paths:
        value = read_json(path)
        checksum = value.get('payload_sha256')
        payload = {k: item for k, item in value.items() if k != 'payload_sha256'}
        core = json.dumps(payload, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False)
        if (value.get('schema') != 'cifar-lab-frozen-study-v1' or value.get('status') != 'frozen'
                or value.get('test_data_accessed') is not False
                or checksum != hashlib.sha256(core.encode('utf-8')).hexdigest()):
            raise ValueError(f'Invalid frozen manifest: {path}')
        manifest_sha = digest(path)
        for item in value['runs']:
            run_id = item['run_id']
            if run_id in result:
                raise ValueError(f'Duplicate run in supplied manifests: {run_id}')
            result[run_id] = (item, manifest_sha)
    return result


def load_prediction(run_id, seed, entries):
    entry, manifest_sha = entries[run_id]
    if entry['seed'] != seed:
        raise ValueError(f'Seed mismatch: {run_id}')
    # Resolve from the project copy, keeping verification independent of the original host path.
    run_dir = ROOT / 'runs' / run_id / 'evaluation/test'
    complete = read_json(run_dir / 'evaluation_complete.json')
    checkpoint_sha = entry['checkpoint_sha256']
    if (complete.get('run_id') != run_id or complete.get('manifest_sha256') != manifest_sha
            or complete.get('checkpoint_sha256') != checkpoint_sha):
        raise ValueError(f'Archive completion marker disagrees with frozen manifest: {run_id}')
    pred_path = run_dir / 'predictions.npz'
    metrics_path = run_dir / 'metrics.json'
    prediction_sha = digest(pred_path)
    if (complete['artifact_sha256'].get(pred_path.name) != prediction_sha
            or complete['artifact_sha256'].get(metrics_path.name) != digest(metrics_path)):
        raise ValueError(f'Archived predictions or metrics changed: {run_id}')
    metrics = read_json(metrics_path)
    meta = metrics['metadata']
    if (meta.get('run_id'), meta.get('seed'), meta.get('manifest_sha256'), meta.get('checkpoint_sha256')) != (
            run_id, seed, manifest_sha, checkpoint_sha):
        raise ValueError(f'Metrics disagree with frozen manifest: {run_id}')
    if (metrics.get('num_samples') != N_TEST or meta.get('split') != 'test'
            or meta.get('synthetic') is not False or meta.get('diagnostic') is not False
            or meta.get('test_data_accessed') is not True
            or meta.get('data_source') != 'official_CIFAR10_verified_md5'
            or meta.get('inference_precision') != 'float32; no autocast'):
        raise ValueError(f'Archive is not an official all-image FP32 test result: {run_id}')
    with np.load(pred_path, allow_pickle=False) as items:
        idx, target, pred, probs = (items[k] for k in ('image_indices', 'y_true', 'y_pred', 'probabilities'))
        names = tuple(items['class_names'].tolist())
    if names != CLASSES or tuple(metrics['class_names']) != CLASSES:
        raise ValueError(f'Inconsistent label order: {run_id}')
    if any(a.shape != (N_TEST,) or a.dtype.kind not in 'iu' for a in (idx, target, pred)):
        raise ValueError(f'Invalid image indices or labels: {run_id}')
    order = idx.argsort()
    idx, target, pred = idx[order], target[order], pred[order]
    if not np.array_equal(idx, np.arange(N_TEST)) or not np.array_equal(
            np.sort(np.asarray(meta['test_indices'])), idx):
        raise ValueError(f'Image-index coverage mismatch: {run_id}')
    if (np.any(target < 0) or np.any(target >= len(CLASSES)) or np.any(pred < 0)
            or np.any(pred >= len(CLASSES)) or not np.all(np.bincount(target, minlength=10) == 1000)):
        raise ValueError(f'Invalid label IDs or class support: {run_id}')
    probs = probs[order]
    if (probs.shape != (N_TEST, len(CLASSES)) or not np.isfinite(probs).all()
            or np.any(probs < 0) or not np.allclose(probs.sum(axis=1), 1, atol=1e-6, rtol=0)
            or not np.array_equal(pred, probs.argmax(axis=1))
            or not math.isclose(float(np.mean(target == pred)), metrics['accuracy'], abs_tol=1e-12)):
        raise ValueError(f'Invalid probability or accuracy data: {run_id}')
    source = {'run_id': run_id, 'predictions_sha256': prediction_sha, 'manifest_sha256': manifest_sha,
              'checkpoint_sha256': checkpoint_sha, 'split_signature': entry['split_signature'],
              'split_content_sha256': entry['split_content_sha256'],
              'training_source_sha256': entry['training_source_sha256'],
              'evaluation_source_sha256': meta['evaluation_source_sha256']}
    return target, pred, probs.max(axis=1), source


def bootstrap_ci(signed_counts, num_seeds, *, repeats, rng):
    """Percentile image bootstrap of paired accuracy deltas, fixing training seeds.

    Each image contributes a signed count across the selected training seeds.
    Sampling category frequencies by multinomial is equivalent to drawing those
    image indices with replacement and applying the same draw to both models
    and every fixed training seed, since only the scalar mean is needed.
    """
    offsets, counts = np.unique(signed_counts, return_counts=True)
    n = counts.sum()
    scores = rng.multinomial(n, counts / n, size=repeats) @ offsets / (n * num_seeds)
    return [float(x) for x in np.quantile(scores, [0.025, 0.975])]


def paired_counts(base, candidate, labels, mask):
    before = base[mask] == labels[mask]
    after = candidate[mask] == labels[mask]
    n = int(before.size)
    counts = [int(np.count_nonzero(x)) for x in (before & after, ~before & after,
                                                  before & ~after, ~before & ~after)]
    return dict(n=n, baseline_accuracy=float(before.mean()), candidate_accuracy=float(after.mean()),
                delta=float((counts[1] - counts[2]) / n), **dict(zip(OUTCOMES, counts)))


def cat_dog_counts(base, candidate, labels):
    for name, opposite in (('cat', 'dog'), ('dog', 'cat')):
        target, wrong = CLASSES.index(name), CLASSES.index(opposite)
        true_class = labels == target
        before, after = base[true_class], candidate[true_class]
        b, c = before == wrong, after == wrong
        yield {'true_class': name, 'wrong_prediction': opposite, 'baseline_count': int(b.sum()),
               'candidate_count': int(c.sum()), 'stayed_same_confusion': int((b & c).sum()),
               'confusion_fixed_to_correct': int((b & (after == target)).sum()),
               'confusion_changed_to_other_wrong_class': int((b & ~c & (after != target)).sum()),
               'new_confusion_from_correct': int(((before == target) & c).sum()),
               'new_confusion_from_other_wrong_class': int((~b & (before != target) & c).sum())}


def write_csv(path, rows, fieldnames=None):
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_intervals(path, rows, pooled, base_name, cand_name):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    labels = [f"Seed {row['seed']}" for row in rows] + ['Fixed-seed average']
    points = rows + [pooled]
    fig, ax = plt.subplots(figsize=(8.2, 3.7), constrained_layout=True)
    for loc, row in enumerate(points):
        x = 100 * row['delta']
        lo, hi = (100 * p for p in row['ci95'])
        color = '#c6592d' if loc == len(rows) else '#145e81'
        ax.hlines(loc, lo, hi, color=color, lw=2)
        ax.plot([lo, hi], [loc, loc], '|', color=color, ms=11)
        ax.plot(x, loc, 'o', color=color, ms=6)
        ax.annotate(f'{x:+.2f} [{lo:+.2f}, {hi:+.2f}]', (hi, loc), xytext=(8, 0),
                    textcoords='offset points', va='center', color=color, fontsize=9)
    lo = min(0.0, min(100 * row['ci95'][0] for row in points))
    hi = max(0.0, max(100 * row['ci95'][1] for row in points))
    pad = max(0.7, (hi - lo) * 0.6)
    ax.set(xlim=(lo - 0.12, hi + pad), yticks=range(len(labels)), yticklabels=labels,
           xlabel='Accuracy difference (percentage points)',
           title=f'{cand_name.split("_")[0]} minus {base_name.split("_")[0]}: paired image bootstrap 95% intervals')
    ax.invert_yaxis()
    ax.axvline(0, color='0.55', ls='--', lw=1)
    ax.grid(axis='x', alpha=0.2)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_transitions(path, rows):
    import matplotlib.pyplot as plt

    label_space = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(8.2, 3.7), constrained_layout=True)
    width = 0.25
    for shift, name, title, color in ((-1, 'corrected', 'Corrected', '#287667'),
                                      (0, 'new_error', 'New error', '#c6592d'),
                                      (1, 'persistent_error', 'Both wrong', '#596168')):
        bars = ax.bar(label_space + shift * width, [r[name] for r in rows], width=width,
                      color=color, label=title)
        ax.bar_label(bars, padding=3, fontsize=9)
    ax.set(xticks=label_space, xticklabels=[f"Seed {r['seed']}" for r in rows],
           ylabel='Test images', title='Paired changes in prediction correctness')
    ax.set_ylim(0, max(r[k] for r in rows for k in OUTCOMES[1:]) * 1.32 + 1)
    ax.legend(frameon=False, ncols=3)
    ax.grid(axis='y', alpha=0.2)
    ax.set_axisbelow(True)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def fmt_ci(row):
    return f"[{100 * row['ci95'][0]:+.2f}, {100 * row['ci95'][1]:+.2f}]"


def write_report(path, base, candidate, seeds, summary, classes, cats_dogs, repeats, rng_seed):
    pooled = summary['fixed_seed_average']
    lines = [f'# {candidate} 相对 {base}：配对准确率与错误迁移', '',
             '本分析只读已冻结的官方 CIFAR-10 测试预测和相关校验文件，未加载新图像、模型或更新既有结果。', '',
             f"固定 {len(seeds)} 对权重的平均准确率差为 **{100 * pooled['delta']:+.2f} 个百分点**；"
             f"配对图像 bootstrap 95% 区间为 **{fmt_ci(pooled)} 个百分点**。", '',
             '## 全图误差迁移', '',
             '| seed | 基线准确率 | 候选准确率 | 差值（百分点） | 图像 95% 区间（百分点） | 都正确 | 改正 | 新增错误 | 都错误 |',
             '|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in summary['seeds']:
        lines.append(f"| {r['seed']} | {r['baseline_accuracy']:.2%} | {r['candidate_accuracy']:.2%} | "
                     f"{100 * r['delta']:+.2f} | {fmt_ci(r)} | {r['both_correct']} | {r['corrected']} | "
                     f"{r['new_error']} | {r['persistent_error']} |")
    lines.extend(['', '“都错误”包括两模型给出相同或不同错误标签。净改正数等于改正数减新增错误数。', '',
                  '## 每类变化', '',
                  '下表为同一真实类别的正确率差，单位为百分点。各训练种子的逐类支持数、错例转移和逐图预测置信度可在 CSV 中复查。', '',
                  '| 真实类 | ' + ' | '.join(f'seed {s}' for s in seeds) + ' | 固定种子均值 |',
                  '|---|' + '---:|' * (len(seeds) + 1)])
    for cls in CLASSES:
        rows = [r for r in classes if r['true_class'] == cls]
        vals = [100 * r['delta'] for r in rows]
        lines.append(f'| {cls} | ' + ' | '.join(f'{v:+.2f}' for v in vals) + f' | {np.mean(vals):+.2f} |')
    lines.extend(['', '## 猫／狗混淆方向', '',
                  '| seed | 真实→错误预测 | 基线数量 | 候选数量 | 仍混淆 | 改对 | 换另一错误类别 | 新增自正确 | 新增自其他错误 |',
                  '|---:|---|---:|---:|---:|---:|---:|---:|---:|'])
    for row in cats_dogs:
        values = list(row.values())
        lines.append(f'| {values[0]} | {values[1]}→{values[2]} | ' + ' | '.join(map(str, values[3:])) + ' |')
    lines.extend(['', '## 方法、限制与复现', '',
                  '预测与指标文件哈希、记录的冻结权重哈希、划分签名、种子、类别顺序、全部 10,000 个原图索引与真实标签均经过核对。',
                  f'按同一图像对两模型的正确性作差，使用 {repeats:,} 次图像重采样（随机种子 {rng_seed}），取第 2.5 与 97.5 百分位。',
                  '固定种子均值先对每张图的跨种子差值求均值，再重采样图像；因此保留同一测试图跨模型、跨种子的依赖关系。',
                  '区间描述给定已训练权重条件下的图像抽样不确定性，不包含训练种子、划分或模型选择的不确定性，也不等于三次训练的样本标准差。',
                  '本结果作为冻结评估的补充解释，不能用于回头选择模型或超参数。', '',
                  '从项目目录运行 `python scripts/analyze_paired_predictions.py` 可复现默认对照。其他组可通过 `--baseline`、`--candidate`、`--seeds`、`--manifest` 和 `--output` 指定；补充冻结清单可重复传入 `--manifest`。', '',
                  '逐图 CSV 包含“至少一个模型判断错误”的全部样本，`image_index` 是官方测试批次中的原始索引。', ''])
    path.write_text('\n'.join(lines), encoding='utf-8')


def analyze(base, candidate, seeds, manifests, output, repeats, rng_seed):
    output = output.resolve()
    if any(output.is_relative_to(ROOT / name) for name in ('runs', 'data')):
        raise ValueError('Analysis outputs must not be written into run archives or data.')
    entries = frozen_entries(manifests)
    shared_labels = None
    sources, overalls, classes, cat_dog, errors, scores = [], [], [], [], [], []
    rng = np.random.default_rng(rng_seed)
    for seed in seeds:
        y_b, b, b_conf, b_source = load_prediction(f'{base}_seed{seed}', seed, entries)
        y_c, c, c_conf, c_source = load_prediction(f'{candidate}_seed{seed}', seed, entries)
        if shared_labels is None:
            shared_labels = y_b
        if not np.array_equal(shared_labels, y_b) or not np.array_equal(shared_labels, y_c):
            raise ValueError(f'Test labels do not match by original image index, seed {seed}.')
        sources.extend((b_source, c_source))
        score = (c == y_b).astype(np.int8) - (b == y_b).astype(np.int8)
        scores.append(score)
        row = {'seed': seed, **paired_counts(b, c, y_b, np.ones(N_TEST, dtype=bool))}
        row['ci95'] = bootstrap_ci(score, 1, repeats=repeats, rng=rng)
        overalls.append(row)
        for i, name in enumerate(CLASSES):
            classes.append({'seed': seed, 'true_class': name, **paired_counts(b, c, y_b, y_b == i)})
        cat_dog.extend({'seed': seed, **row} for row in cat_dog_counts(b, c, y_b))
        for idx in np.flatnonzero((b != y_b) | (c != y_b)):
            outcome = 'corrected' if c[idx] == y_b[idx] else 'new_error' if b[idx] == y_b[idx] else 'persistent_error'
            errors.append({'seed': seed, 'image_index': int(idx), 'true_class': CLASSES[y_b[idx]],
                           'baseline_prediction': CLASSES[b[idx]], 'candidate_prediction': CLASSES[c[idx]],
                           'baseline_confidence': float(b_conf[idx]), 'candidate_confidence': float(c_conf[idx]),
                           'outcome': outcome})
    for key in ('split_signature', 'split_content_sha256', 'training_source_sha256'):
        if len({source[key] for source in sources}) != 1:
            raise ValueError(f'The supplied runs disagree on {key}.')
    joint_score = np.sum(scores, axis=0)
    pooled = {'delta': float(joint_score.mean() / len(seeds)),
              'ci95': bootstrap_ci(joint_score, len(seeds), repeats=repeats, rng=rng)}
    summary = {'baseline': base, 'candidate': candidate, 'image_count': N_TEST, 'seeds': overalls,
               'fixed_seed_average': pooled, 'bootstrap': {'repeats': repeats, 'seed': rng_seed,
                   'unit': 'shared test image indices', 'method': 'paired percentile; fixed trained models and seeds'},
               'sources': sources}
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / 'per_seed.csv', [{**{k: v for k, v in row.items() if k != 'ci95'},
                                        'ci95_low': row['ci95'][0], 'ci95_high': row['ci95'][1]}
                                       for row in overalls])
    write_csv(output / 'per_class.csv', classes)
    write_csv(output / 'cat_dog_transitions.csv', cat_dog)
    write_csv(output / 'error_transitions_by_image.csv', errors,
              ('seed', 'image_index', 'true_class', 'baseline_prediction', 'candidate_prediction',
               'baseline_confidence', 'candidate_confidence', 'outcome'))
    plot_intervals(output / 'paired_bootstrap_ci.png', overalls, pooled, base, candidate)
    plot_transitions(output / 'error_transitions.png', overalls)
    (output / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    write_report(output / 'PAIRED_ANALYSIS.md', base, candidate, seeds, summary, classes, cat_dog, repeats, rng_seed)
    return pooled


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', default='B_resnet18')
    parser.add_argument('--candidate', default='E_se_resnet18_cutout')
    parser.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
    parser.add_argument('--manifest', type=Path, action='append')
    parser.add_argument('--output', type=Path, default=DEFAULT_OUT)
    parser.add_argument('--repeats', type=int, default=20_000)
    parser.add_argument('--bootstrap-seed', type=int, default=2026)
    args = parser.parse_args()
    if (args.baseline == args.candidate or any(not re.fullmatch(r'[A-Za-z0-9_-]+', s)
                                            for s in (args.baseline, args.candidate))):
        parser.error('Specify two distinct run-name prefixes.')
    seeds = sorted(set(args.seeds))
    if len(seeds) != len(args.seeds) or any(s < 0 for s in seeds) or args.repeats < 1000 or args.bootstrap_seed < 0:
        parser.error('Use unique nonnegative seeds and at least 1,000 bootstrap replicates.')
    if (args.baseline, args.candidate) != ('B_resnet18', 'E_se_resnet18_cutout') and args.output == DEFAULT_OUT:
        parser.error('Specify a separate --output for a different comparison.')
    pooled = analyze(args.baseline, args.candidate, seeds, args.manifest or [DEFAULT_MANIFEST],
                     args.output, args.repeats, args.bootstrap_seed)
    print(f"Mean fixed-seed delta: {100 * pooled['delta']:+.3f} pp; paired 95% image CI {fmt_ci(pooled)} pp")
    print(f'Wrote {args.output.resolve()}')


if __name__ == '__main__':
    main()
