"""Plot the main-decoder length effect for groups determined from training German."""
from pathlib import Path
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .report import COLORS
ROOT = Path(__file__).resolve().parents[1]


def main():
    source = ROOT / "results/test/length_effect.csv"
    if not source.exists():
        source = ROOT / "results/official_test/length_effect.csv"
    with source.open(encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if r["count"]]
    assert len(rows) == 4
    plt.rcParams.update({"font.sans-serif": ["Microsoft YaHei","Noto Sans CJK SC","DejaVu Sans"],
                         "axes.unicode_minus": False, "font.size":8.5})
    fig, (a,b) = plt.subplots(1,2,figsize=(7.01,2.72))
    fig.subplots_adjust(left=.061,right=.986,top=.837,bottom=.254,wspace=.295)
    for i,m in enumerate("AUBC"):
        a.plot(range(4),[float(x[m]) for x in rows],label=m,color=COLORS[m],lw=1.65,
               marker=["o","s","^","D"][i], ms=4.6, ls=["-",":","-","--"][i],mew=.9,mfc="white")
    a.set_ylim(20,45)
    a.set_yticks([20,25,30,35,40,45])
    a.set_title("分组语料 BLEU-4",fontweight="bold",loc="left",fontsize=10,pad=8)
    a.legend(loc="upper center", bbox_to_anchor=(.5,-.198),ncol=4,columnspacing=.9,handlelength=1.2,
             handletextpad=.35,frameon=False)
    for i,r in enumerate(rows):
        lo,hi = float(r["lower"]),float(r["upper"])
        gap = float(r.get("B_minus_U", r.get("delta")))
        b.plot([i,i],[lo,hi],color=COLORS["B"],lw=1.8)
        b.scatter([i],[gap],color=COLORS["B"],s=25,zorder=6)
        b.text(i,hi+.6,f"+{gap:.2f}",ha="center",va="bottom",fontsize=8)
    b.set_ylim(0,20)
    b.set_yticks([0,5,10,15,20])
    b.set_title("动态加权相对均值的增益（B − U）",fontweight="bold",loc="left",fontsize=10,pad=8)
    for ax in (a,b):
        ax.set_xticks(range(4),["≤8","9–11","12–13","≥14"])
        ax.set_xlim(-.34,3.34)
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        ax.grid(axis="y",color="#D3DDE1",linewidth=.6)
        ax.tick_params(length=0,pad=5,colors="#384B60")
        ax.title.set_color("#182C41")
    b.set_xlabel("德语原句词数",labelpad=6)
    out = ROOT / "results/paper"
    out.mkdir(parents=True,exist_ok=True)
    fig.savefig(out / "length.png", dpi=360)
    plt.close(fig)


if __name__ == "__main__":
    main()
