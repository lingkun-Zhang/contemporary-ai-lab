"""Plot seed-0 training curves from the archived epoch-by-epoch CSV files."""
import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager


def read_history(directory, run):
    with (directory / f"{run}_seed0.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if [int(row["epoch"]) for row in rows] != list(range(1, 101)):
        raise ValueError(f"Incomplete training history for {run}")
    return {key: np.array([float(row[key]) for row in rows])
            for key in ("train_accuracy", "val_accuracy", "train_loss", "val_loss")}


def format_axes(ax, title, xticks, yticks, ylim):
    ax.set_title(title, loc="left", fontsize=7.6, pad=4)
    ax.set_xticks(xticks)
    ax.set_yticks(yticks)
    ax.set_ylim(ylim)
    ax.grid(axis="y", color="#d8dce0", linewidth=0.5, zorder=0)
    ax.spines[["right", "top"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#78828b")
    ax.tick_params(length=2.1, width=0.5, pad=1.5, labelsize=6.6, color="#78828b")
    ax.margins(x=0.015)


def plot(history_dir, output):
    fonts = {font.name for font in font_manager.fontManager.ttflist}
    family = next((name for name in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei",
                                     "PingFang SC", "Source Han Sans SC") if name in fonts), None)
    if family is None:
        raise RuntimeError("Install a Chinese sans-serif font to render the axis titles.")
    plt.rcParams.update({"font.family": family, "font.size": 7, "axes.linewidth": 0.55})
    epochs = np.arange(1, 101)
    a = read_history(history_dir, "A_tinycnn")
    series = [(label, read_history(history_dir, run)["val_accuracy"] * 100, color, style)
              for label, run, color, style in (
                  ("B", "B_resnet18", "#55575b", "-"),
                  ("D", "D_resnet18_cutout", "#bb5716", "--"),
                  ("E", "E_se_resnet18_cutout", "#195c9b", "-"))]

    fig, axes = plt.subplots(2, 2, figsize=(3.56, 3.03))
    fig.subplots_adjust(left=.103, right=.968, top=.838, bottom=.122, wspace=.37, hspace=.63)
    acc, residual = axes[0]
    loss, zoom = axes[1]
    fig.text(.102, .958, "(a)  TinyCNN", fontsize=8.3, fontweight="bold")
    fig.text(.607, .958, "(b)  ResNet18", fontsize=8.3, fontweight="bold")
    for mode, label, color, style in (("train", "训练", "#195c9b", "-"),
                                      ("val", "验证", "#bb5716", "--")):
        acc.plot(epochs, a[f"{mode}_accuracy"] * 100, style, lw=.82, color=color, label=label)
        loss.plot(epochs, a[f"{mode}_loss"], style, lw=.82, color=color)
    for label, values, color, style in series:
        residual.plot(epochs, values, style, color=color, lw=.78, label=label)
        zoom.plot(epochs[-10:], values[-10:], style, color=color, lw=.9)

    residual.axvspan(91, 100, color="#e5e8ec", zorder=-1)
    for ax, left, ncol in ((acc, .10, 2), (residual, .604, 3)):
        fig.legend(*ax.get_legend_handles_labels(), loc="center left",
                   bbox_to_anchor=(left, .918), bbox_transform=fig.transFigure,
                   borderaxespad=0, frameon=False, fontsize=6.9, ncol=ncol,
                   handlelength=1.4, handletextpad=.25, columnspacing=.64)
    format_axes(acc, "准确率（%）", [1, 50, 100], [20, 40, 60, 80, 100], (20, 100))
    format_axes(residual, "验证准确率（%）", [1, 50, 100], [20, 40, 60, 80, 100], (20, 100))
    format_axes(loss, "交叉熵损失", [1, 50, 100], [0, .5, 1, 1.5], (0, 1.65))
    format_axes(zoom, "末十轮验证准确率（%）", [91, 95, 100], [95, 95.5, 96], (94.92, 96.02))
    for ax in (loss, zoom):
        ax.set_xlabel("训练轮次", fontsize=7, labelpad=1.8)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=420, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("history_dir", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plot(args.history_dir, args.output)
