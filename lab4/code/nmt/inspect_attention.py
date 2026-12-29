"""Plot greedy validation attention and check Transformer masks on CPU."""
import argparse
import json
import os
from pathlib import Path
from textwrap import fill

# On Windows, NumPy's MKL and torch can load incompatible OpenMP libraries.
# Keep MKL sequential in this plotting process, without bypassing runtime checks.
if os.name == "nt" and __name__ == "__main__":
    os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import LinearSegmentedColormap

from .data import BOS, EOS, PAD, load_pairs, tokenizer
from .inference import restore
from .search import generate


INK, GRAY, TEAL = "#142f45", "#536b7c", "#096e6d"
COLORS = LinearSegmentedColormap.from_list("attention", ["#f3f8fb", "#84d6d0", "#007775", "#102d49"])
COLORS.set_bad("#e3e6ea")


def pieces(sp, tokens):
    special = {PAD: "PAD", BOS: "BOS", EOS: "EOS"}
    return [special.get(i, sp.id_to_piece(i).replace("▁", "·")) for i in tokens.tolist()]


def ticks(ax, keys, queries):
    ax.set_xticks(range(len(keys)), keys, rotation=60, ha="right", rotation_mode="anchor")
    ax.set_yticks(range(len(queries)), queries)
    ax.tick_params(length=0, labelsize=9, colors=INK, pad=5)
    for tick in ax.get_xticklabels() + ax.get_yticklabels():
        if tick.get_text() in {"PAD", "BOS", "EOS"}:
            tick.set_color("#94442d")
            tick.set_weight("bold")
    ax.spines[:].set_visible(False)


@torch.inference_mode()
def greedy_map(model, src, max_len):
    pred = generate(model, src, max_len=max_len, beam=1)
    # Replay the generated prefix, never the reference. Row i predicts pred[i]
    # from the previous token (BOS for row 0), including the step predicting EOS.
    prefix = torch.cat([pred.new_full((1, 1), BOS), pred[:, :-1]], dim=1)
    _, weights = model.decode(prefix, model.encode(src), return_attention=True)
    torch.testing.assert_close(weights.sum(-1), torch.ones_like(pred, dtype=torch.float32))
    return pred[0], weights[0].numpy()


def plot_translation(run, sp, pair, models, max_len):
    labels = pieces(sp, pair.src)
    width = max(6.4, 0.26 * len(labels) + 1.6)  # inches per panel
    source = fill(pair.de, int(2 * width * 9))
    ref = fill(pair.en, int(2 * width * 9))
    plots = []
    for name, model in models.items():
        ids, weights = greedy_map(model, pair.src[None], max_len)
        sentence = sp.decode(ids.tolist())
        key = name[0]
        recorded = run / key / "predictions.jsonl"
        if recorded.exists():
            with recorded.open(encoding="utf-8") as f:
                for line in f:
                    row = json.loads(line)
                    if row["line"] == pair.line:
                        if (row["de"], row["reference"], row["hypothesis"]) != (pair.de, pair.en, sentence):
                            print(f"Warning: {key} CPU translation differs from saved output at {pair.line}")
                        else:
                            print(f"{key} line {pair.line}: CPU translation matches saved output")
                        break
        sentence = sentence or "(empty translation)"
        if ids[-1] != EOS:
            sentence += "  [length cap]"
        plots.append((name, pieces(sp, ids), weights, fill(sentence, int(width * 9))))

    head = 1.0 + 0.26 * (source.count("\n") + ref.count("\n") + 2)
    top = head + 0.48 + 0.26 * max(x[3].count("\n") + 1 for x in plots)
    rows = max(len(x[1]) for x in plots)
    panel_h = max(2.4, rows * 0.24)
    height = top + panel_h + 2.0
    fig = plt.figure(figsize=(2 * width, height))
    fig.text(.03, 1 - .39 / height, f"Source attention   /   Validation line {pair.line}",
             size=17, weight="bold", color=INK)
    for y, label, value in [(.66, "German", source),
                            (.66 + .26 * (source.count("\n") + 1), "Reference", ref)]:
        fig.text(.03, 1 - y / height, label, color=TEAL, va="top", weight="bold")
        fig.text(.12, 1 - y / height, value, color=INK, va="top", size=11)

    # Identical linear color limits for both maps. Rows are generated tokens,
    # not a common alignment between two different translations.
    peak = max(x[2].max() for x in plots)
    for i, (name, target, weights, sentence) in enumerate(plots):
        left = i * .5
        fig.text(.03 + left, 1 - head / height, name, size=12, color=TEAL, weight="bold")
        fig.text(.03 + left, 1 - (head + .18) / height, sentence, va="top", color=INK, size=10.5)
        h = max(.65, panel_h * len(target) / rows)
        ax = fig.add_axes([left + 1.42 / (2 * width), 1 - (top + h) / height,
                           (width - 1.68) / (2 * width), h / height])
        im = ax.imshow(weights, cmap=COLORS, vmin=0, vmax=peak, aspect="auto", interpolation="nearest")
        ticks(ax, labels, target)
    bar = fig.add_axes([.75, .45 / height, .21, .115 / height])
    fig.colorbar(im, cax=bar, orientation="horizontal").ax.tick_params(labelsize=8, colors=GRAY)
    fig.text(.03, .52 / height, "Columns show German tokens. Rows show greedy output tokens.  · marks a word start.",
             color=GRAY, size=9)
    fig.text(.03, .27 / height, "BOS begins the source. EOS marks the end of a sequence. Both plots use the same weight scale.",
             color=GRAY, size=9)
    path = run / f"attention_{pair.line}.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    print(path)


@torch.inference_mode()
def plot_masks(run, sp, pair, model):
    # Append a real PAD position on both axes so that even a one-item batch
    # exercises key and query masking. Decoder input includes BOS but not EOS.
    src = torch.cat([pair.src, torch.tensor([PAD])])
    tgt = torch.cat([pair.target[:-1], torch.tensor([PAD])])
    source, target = src.ne(PAD), tgt.ne(PAD)
    allowed = {
        "Encoder self": source[:, None] & source[None, :],
        "Decoder self": (target[:, None] & target[None, :]).tril(),
        "Decoder cross": target[:, None] & source[None, :],
    }
    captured = {}
    handles = []

    def record(module, name):
        def hook(_, inputs, output):
            mask = allowed[name]
            heads = output[1][0]
            torch.testing.assert_close(inputs[2][0, 0], mask)
            torch.testing.assert_close(heads[:, ~mask], torch.zeros_like(heads[:, ~mask]),
                                       rtol=0, atol=0)
            torch.testing.assert_close(heads.sum(-1), mask.any(-1).float().expand(heads.shape[:2]))
            captured[name] = heads.mean(0).numpy()
        handles.append(module.register_forward_hook(hook))

    for block in model.encoder:
        record(block.self_attn, "Encoder self")
    for block in model.decoder:
        record(block.self_attn, "Decoder self")
        record(block.cross_attn, "Decoder cross")
    try:
        model(src[None], tgt[None])
    finally:
        for handle in handles:
            handle.remove()

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 6.4))
    fig.subplots_adjust(left=.066, right=.98, top=.74, bottom=.23, wspace=.34)
    fig.text(.025, .91, "Transformer mask checks", color=INK, weight="bold", size=18)
    fig.text(.025, .84, f"Validation line {pair.line}    /    All layers and heads checked. "
             "Cells show the last layer's mean weight over four heads.", color=GRAY, size=11)
    for ax, (name, mask) in zip(axes, allowed.items()):
        data = captured[name]
        ax.imshow(np.where(mask.numpy(), data, np.nan), cmap=COLORS, vmin=0, vmax=1,
                  interpolation="nearest", aspect="auto")
        for (i, j), value in np.ndenumerate(data):
            text = f"{value:.2f}" if mask[i, j] else "×"
            color = ("white" if value > .52 else INK) if mask[i, j] else "#74818c"
            ax.text(j, i, text, ha="center", va="center", fontsize=8.5, color=color)
        ticks(ax, pieces(sp, tgt if name == "Decoder self" else src),
              pieces(sp, src if name == "Encoder self" else tgt))
        ax.set_title(name + "-attention", size=12, color=TEAL, pad=12, weight="bold")
    fig.text(.025, .065, "×   Blocked positions were exactly zero before rounding. "
             "Each valid row sums to one. PAD rows sum to zero. Rows are queries and columns are keys.",
             color=GRAY, size=10)
    path = run / "masks.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    print(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--line", type=int, nargs="+", default=[79], help="1-based validation lines")
    parser.add_argument("--max-len", type=int, help="Defaults to the checkpoint's generation limit")
    args = parser.parse_args()
    torch.set_num_threads(2)
    sp = tokenizer()
    val = load_pairs(sp, "val")
    if (not all(1 <= n <= len(val) for n in args.line)
            or (args.max_len is not None and not 1 <= args.max_len <= 512)):
        parser.error(f"--line must be 1..{len(val)} and --max-len must be 1..512")
    (b, bc), (c, cc) = (restore(args.run / key / "best.pt", torch.device("cpu")) for key in ("B", "C"))
    if args.max_len is None and bc["max_len"] != cc["max_len"]:
        parser.error("Checkpoints disagree on the length limit. Specify --max-len.")
    plot_masks(args.run, sp, val[164], c)  # Short line, eight tokens per side before padding.
    models = {"B   /   GRU dot attention": b,
              "C   /   Transformer, final layer, mean of four heads": c}
    for n in args.line:
        plot_translation(args.run, sp, val[n - 1], models, args.max_len or bc["max_len"])


if __name__ == "__main__":
    main()
