"""Summarize matched runs, validate row alignment and plot the learning curves."""
import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


COLORS = dict(A="#315e91", U="#9767b8", B="#008575", C="#cb5728", S="#925026")
LABELS = dict(A="A 末状态 GRU", U="U 均值 GRU", B="B 注意力 GRU", C="C Transformer", S="S 缩放点积 GRU")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def histories(run):
    cfg = read(run / "run.json")
    result, orders = {}, {}
    for model in cfg["models"]:
        with (run / model / "history.csv").open(encoding="utf-8") as fh:
            history = list(csv.DictReader(fh))
        if not history:
            raise ValueError(f"Empty training log for {model}")
        for expected, row in enumerate(history, 1):
            epoch = int(row["epoch"])
            if epoch != expected or not all(math.isfinite(float(row[k])) for k in
                    ("train_loss", "grad_norm", "grad_max", "val_nll", "bleu4")):
                raise ValueError(f"Invalid history row {expected} for {model}")
            batch = (row["batch_hash"], row["target_tokens"], row["step"])
            if orders.setdefault(epoch, batch) != batch:
                raise ValueError(f"Different batches for {model} in epoch {epoch}")
        best = read(run / model / "best.json")
        if best["epoch"] != int(max(history, key=lambda r: (float(r["bleu4"]), -float(r["val_nll"])))["epoch"]):
            raise ValueError("Selected epoch inconsistent with validation history")
        result[model] = history
    return result


def training_summary(history):
    """Distinguish cost to reach quality from cost to select a checkpoint."""
    last_common = min(map(len, history.values()))
    rows = []
    for model, log in history.items():
        shared = log[last_common - 1]
        best = max(log, key=lambda x: (float(x["bleu4"]), -float(x["val_nll"])))
        total = sum(float(x["train_seconds"]) for x in log)
        if not math.isclose(total, float(log[-1]["cumulative_train_sec"])):
            raise ValueError(f"Training times inconsistent for {model}")
        record = dict(model=model, epochs=len(log), total_train_sec=total,
                      mean_epoch_sec=total / len(log),
                      target_tokens_sec=sum(int(x["target_tokens"]) for x in log) / total,
                      common_epoch=last_common, common_steps=int(shared["step"]),
                      common_bleu4=float(shared["bleu4"]), best_epoch=int(best["epoch"]),
                      best_bleu4=float(best["bleu4"]), best_train_sec=float(best["cumulative_train_sec"]),
                      min_nll_epoch=int(min(log, key=lambda x: float(x["val_nll"]))["epoch"]))
        for threshold in (25, 27, 30):
            hit = next((r for r in log if float(r["bleu4"]) >= threshold), None)
            record[f"first_bleu{threshold}_epoch"] = int(hit["epoch"]) if hit else None
            record[f"first_bleu{threshold}_sec"] = float(hit["cumulative_train_sec"]) if hit else None
        rows.append(record)
    return rows


def efficiency(run, history):
    from .diagnostics import write_csv
    rows = training_summary(history)
    write_csv(run / "training_summary.csv", list(rows[0]), rows)
    fig, ax = plt.subplots(figsize=(9.8, 5))
    fig.subplots_adjust(left=.083, right=.972, bottom=.23, top=.76)
    fig.text(.043, .895, "达到相同翻译质量，需要训练多久？", fontsize=17,
             weight="bold", color="#172d42")
    fig.text(.043, .82, "每个点为一轮结束时的验证 BLEU-4。横轴仅计训练，空心圈表示选中的轮次。",
             fontsize=10, color="#536b7c")
    for row in rows:
        code = row["model"]
        xs = [float(x["cumulative_train_sec"]) / 60 for x in history[code]]
        ys = [float(x["bleu4"]) for x in history[code]]
        ax.plot(xs, ys, color=COLORS[code], marker="o", ms=3.5, lw=1.8, label=LABELS[code])
        ax.scatter(row["best_train_sec"] / 60, row["best_bleu4"], s=86,
                   facecolor="none", edgecolor=COLORS[code], zorder=5)
    ax.set_xlim(left=0)
    ax.set_xlabel("累计训练时间（分钟）", color="#536b7c")
    ax.set_ylabel("验证 BLEU-4", color="#536b7c")
    ax.margins(y=.10)
    ax.tick_params(colors="#536b7c", length=0, pad=6)
    ax.spines[:].set_visible(False)
    ax.grid(axis="y", color="#dee5eb", linewidth=.8)
    ax.set_axisbelow(True)
    fig.legend(*ax.get_legend_handles_labels(), ncol=4, frameon=False, loc="lower center",
               bbox_to_anchor=(.5, .008))
    fig.savefig(run / "efficiency.png", dpi=150)
    plt.close(fig)


def export(run, indices):
    table = []
    for path in sorted((run / "eval").glob("*/*/metrics.json")):
        item = read(path)
        with (path.parent / "predictions.jsonl").open(encoding="utf-8") as fh:
            rows = [json.loads(line) for line in fh]
        expected_ids = indices["val"] if item["split"] == "val" else list(range(1, 1001))
        if item["count"] != len(expected_ids) or [r["line"] for r in rows] != expected_ids:
            raise ValueError(f"Prediction IDs wrong in {path}")
        if sum(not r["ended"] for r in rows) != item["truncated"]:
            raise ValueError(f"Length cap count inconsistent in {path}")
        if "reload_matches" in item and item["reload_matches"] != len(rows):
            print(f"Warning: greedy outputs differ after reload for {path}")
        table.append(item)
    if not table:
        raise ValueError("Run nmt.evaluate first")
    with (run / "scores.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        keys = list(dict.fromkeys(k for row in table for k in row))
        writer = csv.DictWriter(fh, fieldnames=keys)
        writer.writeheader()
        writer.writerows(table)


def curves(run, history, indices):
    plt.rcParams.update({"font.sans-serif": ["Microsoft YaHei", "Noto Sans CJK SC", "DejaVu Sans"],
                         "axes.unicode_minus": False, "font.size": 10})
    fig, axs = plt.subplots(1, 3, figsize=(12.8, 4.85))
    fig.subplots_adjust(left=.057, right=.978, bottom=.22, top=.71, wspace=.27)
    dark = "#172d42"
    fig.text(.04, .895, "德译英   /   训练与验证曲线", fontsize=18, weight="bold", color=dark)
    fig.text(.04, .812, f"Multi30k     训练 {len(indices['train']):,} 对     验证 {len(indices['val']):,} 对"
             "     每轮验证使用贪心解码", color="#536b7c", fontsize=11)
    for ax, key, name in zip(axs, ("train_loss", "val_nll", "bleu4"),
                             ("训练损失", "验证负对数似然", "验证 BLEU-4")):
        for code, rows in history.items():
            xs = [int(x["epoch"]) for x in rows]
            ys = [float(x[key]) for x in rows]
            ax.plot(xs, ys, color=COLORS[code], marker="o", ms=4, lw=1.9, label=LABELS[code])
            if key == "bleu4":
                best = read(run / code / "best.json")["epoch"] - 1
                ax.scatter(xs[best], ys[best], s=75, facecolor="none", edgecolor=COLORS[code], zorder=6)
        ax.set_title(name, fontsize=12, color=dark, weight="bold", loc="left", pad=9)
        ax.grid(axis="y", color="#dee5eb", linewidth=.8)
        ax.set_axisbelow(True)
        ax.margins(x=.065, y=.13)
        ax.tick_params(colors="#536b7c", length=0, pad=6)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=7))
        ax.set_xlabel("训练轮次", color="#536b7c")
        ax.spines[:].set_visible(False)
    handles, labels = axs[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncol=4, loc="lower left", bbox_to_anchor=(.035, .01))
    fig.text(.95, .052, "空心圈标出各模型选中的轮次", ha="right", color="#536b7c")
    fig.savefig(run / "curves.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    run = parser.parse_args().run
    indices = read(run / "indices.json")
    h = histories(run)
    export(run, indices)
    curves(run, h, indices)
    efficiency(run, h)
    print(f"Verified batches, selection and evaluation rows. See {run} for scores and training curves.")


if __name__ == "__main__":
    main()
