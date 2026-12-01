"""Evaluate confidence-based routing from saved validation and test predictions."""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np


# Convolution and fully connected multiply-accumulates per image, report section 6.2.
TINY_MAC = 38_634_752
LARGE_MAC = 555_509_760


def read_predictions(root, name, split, size):
    path = root / "runs" / name / "evaluation" / split / "predictions.npz"
    with np.load(path, allow_pickle=False) as archive:
        ids = archive["image_indices"]
        order = np.argsort(ids)
        labels = archive["y_true"][order]
        probs = archive["probabilities"][order]
        pred = archive["y_pred"][order]
        if (ids.shape != (size,) or np.unique(ids).size != size or
                probs.shape != (size, 10) or not np.isfinite(probs).all() or
                not np.allclose(probs.sum(axis=1), 1, atol=1e-5) or
                not np.array_equal(pred, probs.argmax(axis=1))):
            raise ValueError(f"Invalid predictions in {path}")
        return ids[order], labels, pred, probs.max(axis=1), archive["class_names"]


def evaluate(root, seed, budget):
    tiny = f"A_tinycnn_seed{seed}"
    large = f"E_se_resnet18_cutout_seed{seed}"
    val_conf = read_predictions(root, tiny, "val", 5000)[3]
    threshold = np.sort(val_conf)[int(len(val_conf) * budget) - 1]
    ids, labels, tiny_pred, confidence, classes = read_predictions(root, tiny, "test", 10000)
    large_ids, large_labels, large_pred, _, large_classes = read_predictions(root, large, "test", 10000)
    if not (np.array_equal(ids, large_ids) and np.array_equal(labels, large_labels)
            and np.array_equal(classes, large_classes)):
        raise ValueError(f"Unpaired test predictions for seed {seed}")
    route = confidence <= threshold
    fraction = route.mean()
    correct_tiny = tiny_pred == labels
    correct_large = large_pred == labels
    correct_routed = np.where(route, correct_large, correct_tiny)
    # Exact expectation when a uniform random subset of the same size is routed.
    random_acc = (1 - fraction) * correct_tiny.mean() + fraction * correct_large.mean()
    return dict(seed=seed, threshold=float(threshold), val_routed=int((val_conf <= threshold).sum()),
                test_routed=int(route.sum()), accuracy_tiny=correct_tiny.mean(),
                accuracy_large=correct_large.mean(), accuracy_random_expected=random_acc,
                accuracy_cascade=correct_routed.mean(), gain_over_random_pp=100*(correct_routed.mean()-random_acc),
                fixed=int((route & ~correct_tiny & correct_large).sum()),
                newly_wrong=int((route & correct_tiny & ~correct_large).sum()),
                mac_fraction_of_large=(TINY_MAC + fraction * LARGE_MAC) / LARGE_MAC)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prediction_root", type=Path, help="Directory containing runs/ (e.g. results/cascade)")
    parser.add_argument("--budget", type=float, choices=(0.1, 0.25, 0.5), default=0.25)
    args = parser.parse_args()
    rows = [evaluate(args.prediction_root, seed, args.budget) for seed in range(3)]
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
