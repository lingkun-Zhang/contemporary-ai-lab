"""Evaluate the validated 2x2 frozen study on the authors' CIFAR-10.1 v6 release."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
import urllib.request

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

SOURCE = 'https://raw.githubusercontent.com/modestyachts/CIFAR-10.1/master/datasets/'
FILES = {
    'cifar10.1_v6_data.npy': (6144128, '2997188e5816f5bd545dc77771b6227828c28146049fcecf3fa10775474cacc6'),
    'cifar10.1_v6_labels.npy': (8128, 'ae40beda001693674edc94d925ee8268cfe68905f8f9aff800c8dcdfcd6c9448'),
}
GROUPS = {'B': 'ResNet18', 'C': '+ SE', 'D': '+ Cutout', 'E': '+ SE + Cutout'}
CONTRASTS = [('D', 'B'), ('E', 'C'), ('C', 'B'), ('E', 'D'), ('E', 'B')]
REPS = 10000
RNG_SEED = 20261118


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def resolve_data(cache):
    cache.mkdir(parents=True, exist_ok=True)
    for name, (size, checksum) in FILES.items():
        path = cache / name
        if not path.exists():
            with urllib.request.urlopen(SOURCE + name, timeout=25) as response:
                payload = response.read(size + 1)
            if len(payload) != size or hashlib.sha256(payload).hexdigest() != checksum:
                raise ValueError(f'Unexpected downloaded bytes: {name}')
            with path.open('xb') as stream:
                stream.write(payload)
        if path.stat().st_size != size or sha(path) != checksum:
            raise ValueError(f'Data checksum mismatch: {path}')
    images, labels = (np.load(cache / name, allow_pickle=False) for name in FILES)
    if (images.dtype != np.uint8 or images.shape != (2000, 32, 32, 3)
            or labels.shape != (2000,) or labels.dtype.kind not in 'iu'
            or not np.array_equal(np.unique(labels, return_counts=True)[0], np.arange(10))
            or not np.array_equal(np.bincount(labels), np.full(10, 200))):
        raise ValueError('Expected CIFAR-10.1 v6: 2,000 RGB images and 200 labels per class')
    return images, labels.astype(np.int64)


def clean_record(entry, known_manifests, digest_file, read_json):
    folder = Path(entry['run_dir']) / 'evaluation' / 'test'
    stamp = read_json(folder / 'evaluation_complete.json')
    meta_doc = read_json(folder / 'metrics.json')
    meta = meta_doc['metadata']
    if (any(x.get('run_id') != entry['run_id'] or x.get('checkpoint_sha256') != entry['checkpoint_sha256']
            for x in (stamp, meta)) or meta.get('split') != 'test' or meta.get('test_data_accessed') is not True
            or stamp['manifest_sha256'] != known_manifests[entry['run_id']]
            or meta['manifest_sha256'] != stamp['manifest_sha256']
            or any(digest_file(folder / name) != stamp['artifact_sha256'][name]
                   for name in ('metrics.json', 'predictions.npz'))):
        raise ValueError(f'Invalid archived original-test evidence: {entry["run_id"]}')
    with np.load(folder / 'predictions.npz', allow_pickle=False) as saved:
        y, p = saved['y_true'], saved['y_pred']
        if (y.shape != (10000,) or p.shape != y.shape or any(a.dtype.kind not in 'iu' for a in (y, p))
                or not np.array_equal(saved['image_indices'], np.arange(len(y)))
                or any(np.any((a < 0) | (a >= 10)) for a in (y, p))
                or np.bincount(y).tolist() != [1000] * 10 or abs(np.mean(p == y) - meta_doc['accuracy']) > 1e-12):
            raise ValueError(f'Original-test prediction alignment mismatch: {entry["run_id"]}')
    return y, p


def bootstrap(integer_scores, labels, rng):
    """Sample image rows within class via multinomial counts (shared pairing)."""
    draws = np.zeros(REPS)
    for cls in range(10):
        values, counts = np.unique(integer_scores[labels == cls], return_counts=True)
        draws += rng.multinomial(counts.sum(), counts / counts.sum(), size=REPS) @ values
    return draws / len(labels) / 3 * 100


def stats(scores, draws):
    scores = np.asarray(scores) * 100
    return {'mean_pp': float(scores.mean()), 'seed_sd_pp': float(scores.std(ddof=1)),
            'by_seed_pp': scores.tolist(), 'image_ci95_pp': np.quantile(draws, [.025, .975]).tolist()}


def make_summary(entries, clean, labels_clean, fresh, labels_v6, manifest_hash, protocol_hash, device):
    rng = np.random.default_rng(RNG_SEED)
    mapping = {g: [next(i for i, e in enumerate(entries) if e['run_id'].startswith(g + '_') and e['seed'] == s)
                   for s in (0, 1, 2)] for g in GROUPS}
    group, contrasts = {}, {}
    for g, positions in mapping.items():
        a, b = clean[positions], fresh[positions]
        ca, va = a.mean(axis=1), b.mean(axis=1)
        a_draw, b_draw = bootstrap(a.sum(axis=0), labels_clean, rng), bootstrap(b.sum(axis=0), labels_v6, rng)
        group[g] = {'original': stats(ca, a_draw), 'v6': stats(va, b_draw), 'drop': stats(ca - va, a_draw - b_draw)}
    for g, h in CONTRASTS:
        a = clean[mapping[g]].astype(np.int8) - clean[mapping[h]]
        b = fresh[mapping[g]].astype(np.int8) - fresh[mapping[h]]
        ca, va = a.mean(axis=1), b.mean(axis=1)
        a_draw, b_draw = bootstrap(a.sum(axis=0), labels_clean, rng), bootstrap(b.sum(axis=0), labels_v6, rng)
        contrasts[f'{g}-{h}'] = {'original': stats(ca, a_draw), 'v6': stats(va, b_draw),
                                  'v6_minus_original': stats(va - ca, b_draw - a_draw)}
    return {'schema': 'cifar-lab-cifar10-1-v6-v1', 'frozen_manifest_sha256': manifest_hash,
            'protocol_sha256': protocol_hash, 'bootstrap_draws': REPS, 'bootstrap_seed': RNG_SEED,
            'device': str(device), 'torch_version': torch.__version__, 'numpy_version': np.__version__,
            'data': {k: {'url': SOURCE + k, 'size': n, 'sha256': h} for k, (n, h) in FILES.items()},
            'runs': [{'run_id': e['run_id'], 'seed': e['seed'], 'checkpoint_sha256': e['checkpoint_sha256'],
                      'clean_accuracy': float(clean[i].mean()), 'v6_accuracy': float(fresh[i].mean())}
                     for i, e in enumerate(entries)], 'groups': group, 'contrasts': contrasts}


def render_figure(path, summary):
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 3.6), layout='constrained',
                              gridspec_kw={'width_ratios': [1, 1.1]})
    for i, (name, g) in enumerate(summary['groups'].items()):
        for k, off, col, lab in [('original', -.12, '#355C9A', 'CIFAR-10'), ('v6', .12, '#D37C37', 'CIFAR-10.1 v6')]:
            values = g[k]['by_seed_pp']
            a.scatter([i + off] * 3, values, color=col, alpha=.46, s=18)
            a.scatter(i + off, g[k]['mean_pp'], color=col, marker='D', s=32, label=lab if i == 0 else None)
    a.set(xticks=range(4), xticklabels=list(GROUPS), ylabel='Top-1 accuracy (%)', title='A  |  Original vs. new images')
    a.legend(frameon=False, fontsize=9)
    for i, name in enumerate(('D-B', 'E-C', 'E-B')):
        for k, off, col in [('original', -.12, '#355C9A'), ('v6', .12, '#D37C37')]:
            s = summary['contrasts'][name][k]
            lo, hi = s['image_ci95_pp']
            b.plot([lo, hi], [i + off, i + off], color=col, lw=1.6)
            b.scatter(s['mean_pp'], i + off, color=col, s=24)
    b.axvline(0, color='#687481', ls='--', lw=.9)
    b.set(yticks=range(3), yticklabels=['Cutout without SE', 'Cutout with SE', 'SE + Cutout vs. baseline'],
          xlabel='Matched accuracy change (percentage points)', title='B  |  Image-paired differences')
    b.invert_yaxis()
    for ax in (a, b):
        ax.spines[['right', 'top']].set_visible(False)
        ax.grid(axis='y' if ax is a else 'x', alpha=.19)
    fig.savefig(path, dpi=240)
    plt.close(fig)


def text_summary(summary):
    out = ['# CIFAR-10.1 v6 外部测试', '', '![原始与外部测试的准确率和配对差](overview.png)', '',
           '三次训练的均值与样本标准差，单位为 %；下降和组间差为百分点。外部集合有 2,000 张新采集的同类图像。', '',
           '| 配置 | 原测试准确率 | v6 准确率 | 原测试减 v6 |', '|---|---:|---:|---:|']
    for g, row in summary['groups'].items():
        out.append(f"| {g} {GROUPS[g]} | {row['original']['mean_pp']:.2f} ± {row['original']['seed_sd_pp']:.2f} | "
                   f"{row['v6']['mean_pp']:.2f} ± {row['v6']['seed_sd_pp']:.2f} | {row['drop']['mean_pp']:+.2f} |")
    out += ['', '| 同种子差值 | 原测试 (pp) | v6 (pp) | 收益变化：v6 减原测试 (pp) |', '|---|---:|---:|---:|']
    for pair, row in summary['contrasts'].items():
        fields = ' | '.join(f"{s['mean_pp']:+.2f} [{s['image_ci95_pp'][0]:+.2f}, {s['image_ci95_pp'][1]:+.2f}]"
                            for s in (row['original'], row['v6'], row['v6_minus_original']))
        out.append(f'| {pair} | {fields} |')
    out += ['', '区间是固定三对权重的 95% 图像重采样区间；同一测试集按类别对同图配对，跨集合分别重采样。区间不涵盖重新训练的波动。',
            '', '数据来源：[CIFAR-10.1 作者发布页](https://github.com/modestyachts/CIFAR-10.1#dataset-releases)。',
            '逐种子结果见 [summary.json](summary.json)；运行前规则见 [protocol.md](protocol.md)。', '']
    return '\n'.join(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--device', choices=['auto', 'cuda', 'cpu'], default='auto')
    args = parser.parse_args()
    root = args.project.resolve()
    sys.path.insert(0, str(root))
    from cifar_lab.common import read_json, utc_now
    from cifar_lab.data import ImageDataset, digest_file
    from cifar_lab.study import _device, _predict, _split, _validated_manifest

    output = root / 'reports/supplementary/cifar10_1_v6'
    output.mkdir(parents=True, exist_ok=True)
    protocol = output / 'protocol.md'
    manifest_path = root / 'runs/_supplementary/combined_frozen_manifest.json'
    manifest_hash = digest_file(manifest_path)
    protocol_content = f'''# CIFAR-10.1 v6：运行前固定的分析规则

- 登记时间（UTC）：{{time}}。冻结清单 SHA-256：`{manifest_hash}`。
- 只用 B、C、D、E 四组各 seed 0/1/2 的已冻结权重。该配置集合恰有完整的三个同种子 2×2 对照。外部结果不用于换权重、选模型、修改预处理或调参。
- 使用作者发布的 2,000 张 CIFAR-10.1 v6 测试图，每类 200 张。以 TensorFlow Datasets 公开 SHA-256 校验文件；按原训练集 RGB 统计量做归一化，沿用官方测试的 FP32 推理及批大小，不使用测试时增强。
- 主比较 D−B 与 E−C（不含或含 SE 时的 Cutout 效果），分别记录每个种子和三种子均值。检验方向是否在新图像上保留，以及收益相对原测试增加或减小。C−B、E−D 和 E−B 为补充比较。报告全部组合及方向，包含不确定结果。
- 采用 10,000 次按类别的图像重采样，固定三个训练种子；同一个测试集保持同图配对，两套测试集独立重采样。报告 95% 百分位区间；训练种子的样本标准差另列，不将图像区间解释成跨训练波动。多项比较为描述性，未作检验校正。
'''
    if protocol.exists():
        if protocol.read_text(encoding='utf-8').splitlines()[2:] != protocol_content.format(time='unused').splitlines()[2:]:
            old = protocol.read_text(encoding='utf-8').splitlines()
            new = protocol_content.format(time='unused').splitlines()
            if len(old) != len(new) or old[3:] != new[3:] or manifest_hash not in old[2]:
                raise ValueError('Existing protocol differs; preserve it and do not silently amend it.')
    else:
        with protocol.open('x', encoding='utf-8') as stream:
            stream.write(protocol_content.format(time=utc_now()))
    if (output / 'complete.json').exists():
        raise FileExistsError('This frozen external evaluation has already completed.')
    print(f'Protocol recorded; validating frozen checkpoints ({manifest_hash[:12]})', flush=True)
    _, manifest, validated_sha = _validated_manifest(manifest_path)
    if validated_sha != manifest_hash:
        raise ValueError('Manifest changed after protocol registration.')
    entries = [e for e in manifest['runs'] if e['run_id'].split('_', 1)[0] in GROUPS]
    if len(entries) != 12 or {(e['run_id'][0], e['seed']) for e in entries} != {(g, s) for g in GROUPS for s in range(3)}:
        raise ValueError('The frozen comparisons are not a full three-seed 2x2 design.')
    known = {}
    for relative in ('runs/_research/final_study_manifest.json', 'runs/_supplementary/additional_clean_manifest.json'):
        p = root / relative
        for e in read_json(p)['runs']:
            if e['run_id'] in known:
                raise ValueError('Duplicate original-test manifest membership.')
            known[e['run_id']] = digest_file(p)
    original = [clean_record(e, known, digest_file, read_json) for e in entries]
    clean_labels = original[0][0]
    if any(not np.array_equal(y, clean_labels) for y, _ in original):
        raise ValueError('Archived original-test labels disagree.')
    print('Checking author data and pinned checksums', flush=True)
    images, labels = resolve_data(root / 'data/cifar10_1_v6')
    indices = np.arange(len(labels))
    split = _split(Path(entries[0]['run_dir']) / 'split.npz', production=True)
    dataset = ImageDataset(images, labels, indices, split['mean'], split['std'])
    device = _device(args.device)
    all_probs = []
    started = time.perf_counter()
    for e in entries:
        model, y, probs, ids, duration = _predict(e, dataset, device)
        del model
        if (not np.array_equal(y, labels) or not np.array_equal(ids, indices)
                or probs.shape != (len(y), 10) or not np.isfinite(probs).all() or np.any(probs < 0)
                or not np.allclose(probs.sum(axis=1), 1, rtol=0, atol=2e-6)):
            raise ValueError('External prediction alignment or probabilities invalid.')
        all_probs.append(probs)
        print(f"{e['run_id']:30} {100 * np.mean(probs.argmax(axis=1) == labels):6.2f}%  {duration:.1f}s", flush=True)
    probs = np.stack(all_probs)
    pred = probs.argmax(axis=2)
    np.savez_compressed(output / 'predictions.npz', image_ids=indices, labels=labels, predicted_labels=pred,
                        probabilities=probs, run_names=np.array([e['run_id'] for e in entries]))
    results = make_summary(entries, np.stack([p == y for y, p in original]), clean_labels,
                           pred == labels, labels, manifest_hash, digest_file(protocol), device)
    results['total_seconds_after_data_load'] = time.perf_counter() - started
    results['training_rgb_mean'] = split['mean'].tolist()
    results['training_rgb_std'] = split['std'].tolist()
    (output / 'summary.json').write_text(json.dumps(results, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    render_figure(output / 'overview.png', results)
    (output / 'summary.md').write_text(text_summary(results), encoding='utf-8')
    checks = {p: digest_file(output / p) for p in ('protocol.md', 'summary.json', 'overview.png', 'predictions.npz', 'summary.md')}
    with (output / 'complete.json').open('x', encoding='utf-8') as stream:
        json.dump({'run_count': len(entries), 'image_count': len(labels), 'sha256': checks, 'completed_utc': utc_now()}, stream, indent=2)
        stream.write('\n')
    print(text_summary(results), flush=True)


if __name__ == '__main__':
    main()
