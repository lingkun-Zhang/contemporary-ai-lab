"""Aggregate the selected Multi30k training logs for the two report figures.

The time median pools every logged epoch of the three fits for one model.
Training totals retain every measurement, including the B/17 epoch 10 delay.
Threshold times are medians over fits, measured at the first qualifying epoch.
"""
import argparse
import csv
import math
from pathlib import Path
from statistics import mean, median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from .report import COLORS, LABELS, histories, read

SEEDS = (17, 29, 43)
MODELS = "AUBC"
GRAD_EPOCHS = 21
KEYS = ("train_loss", "val_nll", "bleu4", "grad_norm", "clip_fraction")
WIDTH = 17.8 / 2.54
INK, GRAY = "#172D42", "#42576B"


def matched_logs(root):
    """Use the pre-test selection; keep original LR B only for the gradient control."""
    data = {key: [] for key in (*MODELS, "B_original")}
    plan = read(root / "frozen.json")
    selected = {(r["model"], r["seed"]): r for r in plan["checkpoints"]}
    for seed in SEEDS:
        orders = {}
        for rec, models in (("alt", "AUBC"), ("base", "B")):
            run = root / f"{rec}_s{seed}"
            h = histories(run)
            for m in models:
                key = "B_original" if rec == "base" and m == "B" else m
                cfg = read(run / m / "config.json")
                if key == "B_original":
                    if cfg["lr"] != .001:
                        raise ValueError("Unexpected reference learning rate")
                else:
                    chosen = selected[m, seed]
                    if (run.name, cfg["lr"], cfg["dropout"], read(run / m / "best.json")["epoch"]) != (
                            chosen["run"], .0005, .1 if m == "C" else .3, chosen["epoch"]):
                        raise ValueError(f"Selection mismatch: {run}/{m}")
                if cfg["seed"] != seed or cfg["bpe_hash"] != plan["tokenizer_sha256"]:
                    raise ValueError(f"Seed or vocabulary mismatch: {run}/{m}")
                rows = h[m]
                for i, r in enumerate(rows, 1):
                    batch = r["batch_hash"], r["target_tokens"], r["step"]
                    if orders.setdefault(i, batch) != batch or int(r["step"]) != 454 * i:
                        raise ValueError(f"Non-matched epoch {i} for {run}/{m}")
                if not math.isclose(sum(float(r["train_seconds"]) for r in rows),
                                    float(rows[-1]["cumulative_train_sec"])):
                    raise ValueError("Logged training durations do not add up")
                data[key].append(rows)
    return data


def means(logs, n):
    """Every epoch uses all seeds. Stop before a missing observation."""
    if len(logs) != len(SEEDS) or min(map(len, logs)) < n:
        raise ValueError("Incomplete set of training epochs")
    return {k: [mean(float(h[i][k]) for h in logs) for i in range(n)] for k in KEYS}


def summary(model, logs, n, grad_epochs):
    times = [float(r["train_seconds"]) for h in logs for r in h]
    n = min(n, min(map(len, logs)))
    grad_epochs = min(grad_epochs, min(map(len, logs)))
    curves = means(logs, max(n, grad_epochs))
    row = dict(model=model, pooled_epochs=len(times), median_epoch_sec=median(times),
               total_train_sec=sum(times), max_epoch_sec=max(times),
               common_epoch=n, common_steps=int(logs[0][n - 1]["step"]),
               common_train_ce=curves["train_loss"][n-1], common_val_nll=curves["val_nll"][n-1],
               common_bleu4=curves["bleu4"][n-1], grad_epochs=grad_epochs,
               mean_grad_norm=mean(curves["grad_norm"][:grad_epochs]),
               mean_clip_fraction=mean(curves["clip_fraction"][:grad_epochs]))
    for threshold in (27, 30, 35):
        hits = [next((r for r in h if float(r["bleu4"]) >= threshold), None) for h in logs]
        row[f"seeds_at_{threshold}"] = sum(t is not None for t in hits)
        # Don't silently discard seeds that failed to reach the threshold.
        row[f"median_epoch_to_{threshold}"] = median(int(t["epoch"]) for t in hits) if all(hits) else None
        row[f"median_train_sec_to_{threshold}"] = median(
            float(t["cumulative_train_sec"]) for t in hits) if all(hits) else None
    return row


def axis(ax, title, n, xticks, yticks, ylim):
    ax.set_title(title, fontsize=9.5, weight="bold", color=INK, pad=5)
    ax.set_xticks(xticks)
    ax.set_xlim(.4, n + .6)
    ax.set_yticks(yticks)
    ax.set_ylim(*ylim)
    ax.tick_params(labelsize=8.3, colors=GRAY, length=0, pad=3)
    ax.set_xlabel("训练轮次", fontsize=9, color=GRAY, labelpad=2)
    ax.grid(axis="y", color="#D8E0E7", lw=.6)
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)


def save(fig, first, path, ncol):
    fig.legend(*first.get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(.5, .998),
               ncol=ncol, frameon=False, fontsize=9, labelcolor=INK, handlelength=2.25,
               columnspacing=1.55, handletextpad=.48, borderaxespad=.2, borderpad=.12)
    fig.savefig(path, dpi=360)
    plt.close(fig)


def main_plot(out, logs, n):
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 7.0 / 2.54))
    fig.subplots_adjust(left=.044, right=.978, bottom=.138, top=.802, wspace=.29)
    specs = [("train_loss", "训练交叉熵（标签平滑）", (2, 3, 4, 5, 6), (1.9, 6.58)),
             ("val_nll", "验证负对数似然", (1.5, 2, 2.5, 3, 3.5, 4), (1.45, 4.43)),
             ("bleu4", "验证 BLEU-4（贪心）", (0, 10, 20, 30, 40), (-.5, 42.5))]
    for ax, (_, title, ticks, limits) in zip(axes, specs):
        axis(ax, title, n, [i for i in (1, 6, 12, 18) if i < n-1] + [n], ticks, limits)
    # Different marker phases and dash patterns keep nearly coincident means visible.
    for m, marker, start, ls in zip(MODELS, ("o", "s", "^", "D"), (2, 5, 3, 0),
                                    ("-", (0, (2, 2)), "-", (0, (3, 1.5)))):
        values = means(logs[m], n)
        for ax, (k, *_) in zip(axes, specs):
            ax.plot(range(1, n + 1), values[k], color=COLORS[m], label=LABELS[m],
                    marker=marker, markevery=(start, 6), ms=3.4, mec=COLORS[m],
                    mfc="white", mew=1, lw=1.35, linestyle=ls)
    save(fig, axes[0], out / "curves.png", 4)


def grad_plot(out, logs, n):
    fig, (left, right) = plt.subplots(1, 2, figsize=(WIDTH, 5.1 / 2.54))
    fig.subplots_adjust(left=.064, right=.98, bottom=.187, top=.742, wspace=.29)
    xs = list(range(1, n-1, 4)) + [n]
    axis(left, "裁剪前的平均梯度范数", n, xs, (.8, 1, 1.2, 1.4, 1.6), (.69, 1.69))
    axis(right, "触发梯度裁剪的批次占比", n, xs, (0, .25, .5, .75, 1), (-.04, 1.06))
    left.axhline(1., lw=.85, color="#718699", ls=(0, (2, 2)))
    right.yaxis.set_major_formatter(PercentFormatter(xmax=1., decimals=0))
    for m, label, color, ls, marker in [
            ("B_original", "注意力 GRU   学习率 0.001", "#536A8B", (0, (3, 1.5)), "s"),
            ("B", "注意力 GRU   学习率 0.0005", COLORS["B"], "-", "o")]:
        v = means(logs[m], n)
        for ax, k in ((left, "grad_norm"), (right, "clip_fraction")):
            ax.plot(range(1, n+1), v[k], label=label, color=color, ls=ls, lw=1.45,
                    marker=marker, ms=3.5, markevery=4, mew=1., mfc="white")
    save(fig, left, out / "gradients.png", 2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    root = parser.parse_args().results
    logs = matched_logs(root)
    n = min(len(h) for m in MODELS for h in logs[m])
    output = root / "paper"
    output.mkdir(exist_ok=True)
    # Early stopping may differ across devices. Compare both rates over matched epochs.
    grad_epochs = min(GRAD_EPOCHS, min(len(h) for m in ("B", "B_original") for h in logs[m]))
    records = [summary(m, logs[m], n, grad_epochs) for m in logs]
    with (output / "summary.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)
    plt.rcParams.update({"font.sans-serif": ["Microsoft YaHei", "Noto Sans CJK SC", "DejaVu Sans"],
                         "axes.unicode_minus": False})
    main_plot(output, logs, n)
    grad_plot(output, logs, grad_epochs)
    print(f"Selected runs share {n} epochs. Summary and figures in {output}")


if __name__ == "__main__":
    main()
