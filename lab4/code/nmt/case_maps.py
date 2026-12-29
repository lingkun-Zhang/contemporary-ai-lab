"""Replay validation prefixes to compare actual readout weights, including a one-step lag."""
import os
if os.name == "nt" and __name__ == "__main__":
    os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
import hashlib
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from .attention_lag import DelayedReadout
from .data import ROOT, tokenizer, load_pairs
from .inference import restore
from .inspect_attention import greedy_map, pieces, COLORS

RESULTS = ROOT / "results"


def view(pair, sp, seed, name, lag=False):
    directory = RESULTS / f"alt_s{seed}" / name
    model, cfg = restore(directory / "best.pt", torch.device("cpu"))
    if (cfg["name"] != name or cfg["seed"] != seed or cfg["lr"] != .0005
            or cfg["dropout"] != (.1 if name == "C" else .3)):
        raise ValueError("Wrong model for plotted example")
    plan = RESULTS / "frozen.json"
    if plan.exists():
        match = next(x for x in json.loads(plan.read_text(encoding="utf-8"))["checkpoints"]
                     if (x["seed"], x["model"]) == (seed, name))
        with (directory / "best.pt").open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        if (directory.parent.name != match["run"] or cfg["best_epoch"] != match["epoch"]
                or digest != match["sha256"]):
            raise ValueError("Wrong selected checkpoint")
    if lag:
        model = DelayedReadout(model, 1.)
        directory = RESULTS / "attention_lag" / f"s{seed}" / "one_step_lag"
    ids, weights = greedy_map(model, pair.src[None], cfg["max_len"])
    text = sp.decode(ids.tolist())
    saved = json.loads((directory / "predictions.jsonl").read_text(encoding="utf-8").splitlines()[pair.line-1])
    if saved["hypothesis"] != text or saved["de"] != pair.de:
        raise ValueError("CPU trace does not match saved generated sentence")
    target = pieces(sp, ids)
    source = pieces(sp, pair.src)
    print(pair.line, name, lag, text)
    print(" ".join(f"{word}:{source[w.argmax()]}={w.max():.2f}" for word,w in zip(target,weights)))
    return source, target, weights


def pair_figure(items, path):
    fig = plt.figure(figsize=(7.02, 3.35))
    for i, (title, (src, target, weights)) in enumerate(items):
        x = .102 + i * .472
        ax = fig.add_axes([x, .215, .335, .676])
        im = ax.imshow(weights, cmap=COLORS, vmin=0, vmax=1, interpolation="nearest", aspect="auto")
        ax.set_xticks(range(len(src)), [s.lstrip("·") for s in src], rotation=44, ha="right", rotation_mode="anchor")
        ax.set_yticks(range(len(target)), [s.lstrip("·") for s in target])
        ax.set_title(title, size=9.5, pad=7, weight="bold", color="#162F42")
        ax.tick_params(axis="both",length=0,labelsize=7.8,pad=3,colors="#20394D")
        for k,tick in enumerate(ax.get_yticklabels()):
            if k and target[k] == target[k-1]:
                tick.set_color("#A43318")
                tick.set_weight("bold")
        ax.spines[:].set_visible(False)
    bar = fig.colorbar(im,cax=fig.add_axes([.935,.215,.012,.676]),ticks=[0,.25,.50,.75,1])
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=0,pad=2,labelsize=7,colors="#20394D")
    fig.savefig(path,dpi=360,bbox_inches="tight",pad_inches=.045)
    plt.close(fig)


def main():
    torch.set_num_threads(2)
    sp = tokenizer()
    data = load_pairs(sp, "val")
    plt.rcParams.update({"font.sans-serif":["Microsoft YaHei","Noto Sans CJK SC","DejaVu Sans"],
                         "axes.unicode_minus":False})
    out = RESULTS / "paper"
    out.mkdir(exist_ok=True, parents=True)
    pair_figure([("正常读取", view(data[229], sp, 29, "B")),
                 ("沿用前一步的注意力", view(data[229], sp, 29, "B", True))], out / "lag.png")
    pair_figure([("B   GRU 点积注意力", view(data[78], sp, 17, "B")),
                 ("C   末层交叉注意力（四头均值）", view(data[78], sp, 17, "C"))], out / "cop.png")


if __name__ == "__main__":
    main()
