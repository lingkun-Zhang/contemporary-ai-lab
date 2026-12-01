"""Auditable classification metrics and publication-ready diagnostic plots.

All accuracy-like quantities are fractions in [0, 1]. A confusion-matrix row
is a true class and a column is a predicted class. ``per_class.accuracy`` is
the proportion of that true class classified correctly (the class recall),
not its precision. Undefined per-class rates are serialized as JSON null.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


def _validated_inputs(y_true: Any, probabilities: Any) -> tuple[np.ndarray, np.ndarray]:
    targets = np.asarray(y_true)
    probs = np.asarray(probabilities, dtype=np.float64)
    if targets.ndim != 1 or probs.ndim != 2:
        raise ValueError("Expected y_true [N] and probabilities [N, C].")
    if len(targets) == 0 or probs.shape[0] != len(targets) or probs.shape[1] < 2:
        raise ValueError("A nonempty matching batch with at least two classes is required.")
    if targets.dtype.kind not in "iu":
        raise ValueError("y_true must contain integer class indices.")
    targets = targets.astype(np.int64, copy=False)
    if np.any(targets < 0) or np.any(targets >= probs.shape[1]):
        raise ValueError("y_true contains an out-of-range class index.")
    if not np.isfinite(probs).all() or np.any(probs < 0) or np.any(probs > 1):
        raise ValueError("Probabilities must be finite values in [0, 1].")
    if not np.allclose(probs.sum(axis=1), 1.0, rtol=1e-5, atol=1e-6):
        raise ValueError("Each probability row must sum to one; pass softmax probabilities.")
    # Remove insignificant floating-point accumulation error, without accepting logits.
    probs = probs / probs.sum(axis=1, keepdims=True)
    return targets, probs


def classification_metrics(y_true: Any, probabilities: Any, n_bins: int = 15) -> dict[str, Any]:
    """Compute accuracy, uncertainty, discrimination, and calibration metrics.

    ECE is top-label expected calibration error using equally spaced confidence
    bins. Macro F1 averages all C declared classes, assigning zero F1 when a
    class has no true or predicted examples. Balanced accuracy averages recall
    over classes with positive support. The Brier score is the multiclass sum
    of squared errors, averaged over examples (not divided by class count).

    The bootstrap interval uses 10,000 percentile resamples and fixed seed
    2026. Sampling the number of correct predictions from Binomial(N, p_hat)
    is exactly equivalent to bootstrapping the binary correctness vector.
    Percentile bootstrap intervals can collapse for all-correct/all-wrong
    samples; the separate Wilson interval remains informative in that case.
    """
    if isinstance(n_bins, bool) or not isinstance(n_bins, (int, np.integer)) or n_bins <= 0:
        raise ValueError("n_bins must be a positive integer.")
    targets, probs = _validated_inputs(y_true, probabilities)
    n, n_classes = probs.shape
    predictions = probs.argmax(axis=1)
    confidence = probs.max(axis=1)
    correct = predictions == targets
    accuracy = float(correct.mean())
    confusion = np.zeros((n_classes, n_classes), dtype=np.int64)
    np.add.at(confusion, (targets, predictions), 1)
    support = confusion.sum(axis=1)
    predicted_support = confusion.sum(axis=0)
    diagonal = confusion.diagonal()
    normalized = np.divide(
        confusion, support[:, None], out=np.zeros_like(confusion, dtype=float),
        where=support[:, None] != 0,
    )

    per_class: list[dict[str, Any]] = []
    f1s: list[float] = []
    recalls: list[float] = []
    for index in range(n_classes):
        true_count, pred_count, hits = map(int, (support[index], predicted_support[index], diagonal[index]))
        recall = hits / true_count if true_count else None
        precision = hits / pred_count if pred_count else None
        f1 = 2.0 * hits / (true_count + pred_count) if true_count + pred_count else 0.0
        f1s.append(f1)
        if recall is not None:
            recalls.append(recall)
        per_class.append({
            "class_index": index, "support": true_count,
            "predicted_count": pred_count, "correct": hits,
            "accuracy": recall, "recall": recall, "precision": precision, "f1": f1,
        })

    bin_indices = np.minimum((confidence * n_bins).astype(int), n_bins - 1)
    reliability: list[dict[str, Any]] = []
    ece = 0.0
    for bin_index in range(n_bins):
        mask = bin_indices == bin_index
        count = int(mask.sum())
        mean_confidence = float(confidence[mask].mean()) if count else None
        empirical_accuracy = float(correct[mask].mean()) if count else None
        if count:
            ece += count / n * abs(empirical_accuracy - mean_confidence)
        reliability.append({
            "lower": bin_index / n_bins, "upper": (bin_index + 1) / n_bins,
            "count": count, "mean_confidence": mean_confidence,
            "accuracy": empirical_accuracy,
        })

    true_probs = np.clip(probs[np.arange(n), targets], 1e-15, 1.0)
    # ||p-one_hot(y)||^2 = ||p||^2 - 2 p_y + 1, avoiding a second N x C array.
    brier = float(np.mean(np.sum(probs * probs, axis=1) - 2 * probs[np.arange(n), targets] + 1))
    bootstrap = np.random.default_rng(2026).binomial(n, accuracy, size=10_000) / n
    boot_lower, boot_upper = np.quantile(bootstrap, [0.025, 0.975])
    z = 1.959963984540054
    denominator = 1.0 + z * z / n
    center = (accuracy + z * z / (2 * n)) / denominator
    radius = z * math.sqrt(accuracy * (1 - accuracy) / n + z * z / (4 * n * n)) / denominator
    return {
        "num_samples": n, "num_classes": n_classes, "accuracy": accuracy,
        "balanced_accuracy": float(np.mean(recalls)), "macro_f1": float(np.mean(f1s)),
        "nll": float(-np.log(true_probs).mean()), "brier": max(0.0, brier),
        "ece": float(ece), "ece_definition": "top-label, equal-width confidence bins",
        "n_bins": int(n_bins), "reliability_bins": reliability,
        "accuracy_ci95": {
            "lower": float(boot_lower), "upper": float(boot_upper),
            "method": "percentile sample bootstrap", "resamples": 10_000, "seed": 2026,
            "limitation": "May be degenerate at accuracy 0 or 1; ignores training-seed variability.",
        },
        "accuracy_wilson_ci95": {"lower": max(0.0, center - radius), "upper": min(1.0, center + radius)},
        "per_class": per_class, "confusion_matrix": confusion.tolist(),
        "confusion_matrix_normalized": normalized.tolist(),
        "metric_definitions": {
            "per_class_accuracy": "correct predictions / true-class support (recall)",
            "macro_f1": "unweighted mean over all declared classes; undefined F1 is zero",
            "brier": "mean sum over classes of squared probability error",
            "confusion_matrix": "rows=true classes, columns=predicted classes",
        },
    }


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _write_json(path: Path, value: Any) -> None:
    def convert(obj: Any) -> Any:
        if isinstance(obj, np.generic):
            return obj.item()
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, Path):
            return str(obj)
        raise TypeError(f"Cannot serialize {type(obj).__name__}")
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False, default=convert) + "\n", encoding="utf-8")


def _plot_confusion(metrics: Mapping[str, Any], names: Sequence[str], output_path: Path) -> None:
    plt = _plt()
    counts = np.asarray(metrics["confusion_matrix"])
    normalized = np.asarray(metrics["confusion_matrix_normalized"])
    size = max(5.0, len(names) * 0.58)
    fig, axes = plt.subplots(1, 2, figsize=(2 * size + 1, size), constrained_layout=True)
    for axis, matrix, title in zip(axes, (counts, normalized), ("Counts", "Normalized by true class")):
        plot = axis.imshow(matrix, cmap="Blues", vmin=0, vmax=1 if matrix is normalized else None)
        fig.colorbar(plot, ax=axis, fraction=0.046, pad=0.04)
        axis.set(xticks=np.arange(len(names)), yticks=np.arange(len(names)),
                 xticklabels=names, yticklabels=names, xlabel="Predicted class", ylabel="True class", title=title)
        plt.setp(axis.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
        threshold = float(matrix.max()) * 0.5
        for row in range(len(names)):
            for column in range(len(names)):
                label = f"{matrix[row, column]:.0%}" if matrix is normalized else str(matrix[row, column])
                axis.text(column, row, label, ha="center", va="center", fontsize=7,
                          color="white" if matrix[row, column] > threshold else "black")
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def _plot_calibration(metrics: Mapping[str, Any], output_path: Path) -> None:
    plt = _plt()
    bins = metrics["reliability_bins"]
    occupied = [entry for entry in bins if entry["count"]]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    axes[0].plot([0, 1], [0, 1], "--", color="gray", label="Perfect calibration")
    axes[0].plot([entry["mean_confidence"] for entry in occupied],
                 [entry["accuracy"] for entry in occupied], "o-", label="Model")
    axes[0].set(xlim=(0, 1), ylim=(0, 1), xlabel="Mean predicted confidence", ylabel="Empirical accuracy",
                title=f"Reliability diagram (ECE={metrics['ece']:.4f})")
    axes[0].legend(loc="upper left")
    centers = [(entry["lower"] + entry["upper"]) / 2 for entry in bins]
    axes[1].bar(centers, [entry["count"] for entry in bins], width=0.9 / len(bins), color="#4c78a8")
    axes[1].set(xlim=(0, 1), xlabel="Predicted confidence", ylabel="Number of images", title="Confidence distribution")
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def _plot_per_class(metrics: Mapping[str, Any], names: Sequence[str], output_path: Path) -> None:
    plt = _plt()
    values = [entry["accuracy"] if entry["accuracy"] is not None else 0 for entry in metrics["per_class"]]
    fig, axis = plt.subplots(figsize=(max(7, len(names) * 0.8), 4), constrained_layout=True)
    bars = axis.bar(names, values, color="#4c78a8")
    axis.set(ylim=(0, 1.12), ylabel="Accuracy within true class (recall)", title="Per-class classification accuracy")
    plt.setp(axis.get_xticklabels(), rotation=35, ha="right")
    for bar, entry in zip(bars, metrics["per_class"]):
        label = f"{entry['accuracy']:.1%}" if entry["accuracy"] is not None else "No samples"
        axis.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.025, label,
                  ha="center", va="bottom", fontsize=8)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def _select_errors(targets: np.ndarray, predictions: np.ndarray, confusion: np.ndarray,
                   image_indices: np.ndarray, max_pairs: int = 6, per_pair: int = 3) -> list[int]:
    """Choose first source-index examples from the most frequent confusion pairs."""
    pairs = [(int(confusion[t, p]), t, p) for t in range(len(confusion)) for p in range(len(confusion))
             if t != p and confusion[t, p] > 0]
    pairs.sort(key=lambda value: (-value[0], value[1], value[2]))
    selected: list[int] = []
    for _, true_class, predicted_class in pairs[:max_pairs]:
        candidates = np.flatnonzero((targets == true_class) & (predictions == predicted_class))
        order = np.argsort(image_indices[candidates], kind="stable")
        selected.extend(candidates[order[:per_pair]].tolist())
    return selected


def save_evaluation_artifacts(output_dir: str | Path, y_true: Any, probabilities: Any,
                              class_names: Sequence[str], image_indices: Any = None,
                              images: Any = None, metadata: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Save complete metrics, predictions, tables, and diagnostic figures.

    Optional images must be raw uint8 [N,H,W,3] images, in prediction order.
    Error examples are selected deterministically from the six most frequent
    directed confusion pairs, first three source indices per pair. The full
    prediction archive is always retained, so examples can be independently
    inspected. Returns the same metric dictionary written to metrics.json.
    """
    targets, probs = _validated_inputs(y_true, probabilities)
    names = list(class_names)
    if len(names) != probs.shape[1] or not all(isinstance(name, str) for name in names):
        raise ValueError("class_names must contain one string per probability column.")
    indices = np.arange(len(targets), dtype=np.int64) if image_indices is None else np.asarray(image_indices)
    if indices.shape != targets.shape or indices.dtype.kind not in "iu":
        raise ValueError("image_indices must be an integer [N] array.")
    if len(np.unique(indices)) != len(indices):
        raise ValueError("image_indices must be unique within an evaluation.")
    raw_images = None if images is None else np.asarray(images)
    if raw_images is not None and (raw_images.ndim != 4 or len(raw_images) != len(targets)
                                   or raw_images.shape[-1] != 3 or raw_images.dtype != np.uint8):
        raise ValueError("images must be raw uint8 [N,H,W,3] RGB images.")
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    metrics = classification_metrics(targets, probs)
    metrics["class_names"] = names
    metrics["metadata"] = dict(metadata or {})
    predictions = probs.argmax(axis=1)
    confidences = probs.max(axis=1)
    np.savez_compressed(output / "predictions.npz", y_true=targets, y_pred=predictions,
                        probabilities=probs.astype(np.float32), image_indices=indices,
                        class_names=np.asarray(names))
    for entry, name in zip(metrics["per_class"], names):
        entry["class_name"] = name
    with (output / "per_class.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(metrics["per_class"][0]))
        writer.writeheader()
        writer.writerows(metrics["per_class"])
    _plot_confusion(metrics, names, output / "confusion_matrix.png")
    _plot_calibration(metrics, output / "calibration.png")
    _plot_per_class(metrics, names, output / "per_class_accuracy.png")
    selected = _select_errors(targets, predictions, np.asarray(metrics["confusion_matrix"]), indices)
    with (output / "misclassified_examples.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=["image_index", "true_class", "predicted_class", "confidence", "pair_count"])
        writer.writeheader()
        for position in selected:
            true_class, predicted_class = int(targets[position]), int(predictions[position])
            writer.writerow({"image_index": int(indices[position]), "true_class": names[true_class],
                             "predicted_class": names[predicted_class], "confidence": float(confidences[position]),
                             "pair_count": metrics["confusion_matrix"][true_class][predicted_class]})
    artifacts = ["metrics.json", "predictions.npz", "per_class.csv", "confusion_matrix.png",
                 "calibration.png", "per_class_accuracy.png", "misclassified_examples.csv"]
    if raw_images is not None:
        plt = _plt()
        rows = max(1, math.ceil(len(selected) / 3))
        fig, axes = plt.subplots(rows, 3, figsize=(9, max(2.5, rows * 2.3)), squeeze=False, constrained_layout=True)
        for axis in axes.flat:
            axis.axis("off")
        for axis, position in zip(axes.flat, selected):
            axis.imshow(raw_images[position], interpolation="nearest")
            axis.set_title(f"#{indices[position]}: {names[targets[position]]} -> {names[predictions[position]]}\n"
                           f"confidence={confidences[position]:.3f}", fontsize=9)
        if not selected:
            axes[0, 1].text(0.5, 0.5, "No misclassified samples", ha="center", va="center")
        fig.suptitle("Frequent confusion pairs: first source-index examples", fontsize=11)
        fig.savefig(output / "misclassified_examples.png", dpi=180)
        plt.close(fig)
        artifacts.append("misclassified_examples.png")
    metrics["error_example_selection"] = "Top six directed confusion pairs; first three source indices per pair"
    metrics["artifact_files"] = artifacts
    _write_json(output / "metrics.json", metrics)
    return metrics


def plot_training_history(history_csv: str | Path, out_dir: str | Path) -> dict[str, str]:
    """Plot train/validation loss, accuracy, and learning rate from a CSV log."""
    with Path(history_csv).open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        fields = ("epoch", "train_loss", "train_accuracy", "val_loss", "val_accuracy", "lr")
        if not reader.fieldnames or not set(fields).issubset(reader.fieldnames):
            raise ValueError(f"History CSV requires columns: {', '.join(fields)}")
        rows = list(reader)
    if not rows:
        raise ValueError("History CSV contains no epochs.")
    values = {key: np.asarray([float(row[key]) for row in rows]) for key in fields}
    if not all(np.isfinite(value).all() for value in values.values()):
        raise ValueError("History contains non-finite values.")
    if any(np.any((values[key] < 0) | (values[key] > 1)) for key in ("train_accuracy", "val_accuracy")):
        raise ValueError("History accuracy values must be fractions in [0, 1].")
    if np.any(np.diff(values["epoch"]) <= 0):
        raise ValueError("History epochs must be strictly increasing.")
    output = Path(out_dir)
    output.mkdir(parents=True, exist_ok=True)
    plt = _plt()
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), constrained_layout=True)
    for axis, suffix, title in zip(axes[:2], ("loss", "accuracy"), ("Cross-entropy loss", "Classification accuracy")):
        axis.plot(values["epoch"], values[f"train_{suffix}"], label="Training")
        axis.plot(values["epoch"], values[f"val_{suffix}"], label="Validation")
        axis.set(xlabel="Epoch", ylabel=title, title=title)
        axis.legend()
        axis.grid(alpha=0.25)
    axes[1].set_ylim(0, 1)
    axes[2].plot(values["epoch"], values["lr"], color="#e45756")
    axes[2].set(xlabel="Epoch", ylabel="Learning rate", title="Learning-rate schedule")
    axes[2].grid(alpha=0.25)
    destination = output / "training_curves.png"
    fig.savefig(destination, dpi=180)
    plt.close(fig)
    return {"training_curves": str(destination)}
