"""Explainer diagrams: depth vs loops (depth_vs_loops.png) and what a MoLT-style loop's attention can read
(molt_attention.png).

    uv run --group analysis python analysis/diagrams/explainers.py   # -> docs/img/diagrams/
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

plt.rcParams.update({"font.family": "serif", "font.size": 12})
OUT = Path(__file__).resolve().parents[2] / "docs" / "img" / "diagrams"; OUT.mkdir(parents=True, exist_ok=True)
BLUE, RED, GREEN, GREY, ORANGE = "#2c6fbb", "#c0392b", "#2e8b57", "#777777", "#f5b041"
LAYER_COLS = ["#d6eaf8", "#d5f5e3", "#fdebd0", "#f5d5e6"]
LOOP_COL = "#e8e1f5"
ITEMS = ["i1", "i2", "i3", "i4", "t"]


def box(ax, x, y, w, h, text, fc="#eef2f7", ec="#333", fs=12, lw=1.2, bold=False):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=fc, ec=ec, lw=lw))
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal")


def arrow(ax, p0, p1, c="#333", lw=1.5, rad=0.0, ls="-", ms=12, sa=4, sb=4):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=ms, color=c, lw=lw, ls=ls,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=sa, shrinkB=sb))


def caption(fig, text, y=0.02, fs=11.5):
    fig.text(0.5, y, text, ha="center", va="bottom", fontsize=fs, wrap=True,
             bbox=dict(fc="#fbfbfb", ec="#ccc", boxstyle="round,pad=0.6"))


# ---------------------------------------------------------------- 1. depth vs loops
def fig1():
    fig, axs = plt.subplots(1, 2, figsize=(10, 7.6))
    for ax in axs: ax.set_xlim(-0.3, 4.9); ax.set_ylim(-0.6, 7.2); ax.axis("off")
    a, b = axs
    a.set_title("Separate layers (SASRec-4)", fontweight="bold")
    b.set_title("Looped (1 layer x 4 loops)", fontweight="bold")
    for ax in axs:
        box(ax, 2, 0.2, 3.2, 0.7, "user history: item embeddings", fc="#f4f6f6")
        box(ax, 2, 6.6, 3.2, 0.7, "predict next item", fc="#f4f6f6")
    for i in range(4):
        y = 1.5 + i * 1.25
        box(a, 2, y, 2.4, 0.8, f"Layer {i+1}\n(own weights W{i+1})", fc=LAYER_COLS[i], fs=11)
        box(b, 2, y, 2.4, 0.8, f"Layer A, loop {i+1}\n(same weights W)", fc=LOOP_COL, fs=11)
        for ax in axs:
            arrow(ax, (2, y - 1.25 + 0.4 if i else 0.55), (2, y - 0.4))
    for ax in axs: arrow(ax, (2, 1.5 + 3 * 1.25 + 0.4), (2, 6.25))
    arrow(b, (3.3, 5.3), (3.3, 1.7), c=GREY, rad=-0.3, lw=1.5, ls="--")
    b.text(4.35, 3.5, "same\nblock,\nreused", fontsize=10, color=GREY, ha="center", va="center")
    a.text(2, -0.55, "4 blocks of weights", ha="center", fontsize=11, color="#444")
    b.text(2, -0.55, "1 block of weights", ha="center", fontsize=11, color="#444")
    fig.suptitle("Depth vs loops: same compute, different weights", fontweight="bold", fontsize=14)
    caption(fig, "Both run 4 blocks in sequence, bottom to top. 'Depth' = 4 different layers.\n"
                 "'Loops' = one layer run 4 times. At serving, a looped model can stop after any loop.", y=0.015)
    fig.tight_layout(rect=(0, 0.12, 1, 0.95)); fig.savefig(OUT / "depth_vs_loops.png", dpi=170); plt.close(fig)


# ---------------------------------------------------------------- 5. attention table (mask)
def fig5():
    n = 5
    fig, axs = plt.subplots(2, 1, figsize=(9, 8.6), gridspec_kw=dict(height_ratios=[1, 1]))

    def draw(ax, groups, title):
        col = 0
        ax.set_title(title, fontweight="bold", fontsize=12.5, loc="left")
        for gname, color, strict in groups:
            for j in range(n):
                for q in range(n):
                    ok = (j < q) if strict else (j <= q)
                    ax.add_patch(Rectangle((col + j, n - 1 - q), 1, 1, fc=color if ok else "white", ec="#bbb", lw=.8))
            ax.text(col + n / 2, n + 0.25, gname, ha="center", va="bottom", fontsize=11, color=color if color != LOOP_COL else "#333")
            for j in range(n):
                ax.text(col + j + .5, -0.35, ITEMS[j], ha="center", va="top", fontsize=9.5)
            col += n + 0.6
        for q in range(n):
            ax.text(-0.3, n - 1 - q + .5, ITEMS[q], ha="right", va="center", fontsize=10)
        ax.add_patch(Rectangle((-0.05, -0.05), col - 0.5, 1.1, fill=False, ec=ORANGE, lw=2.5))
        ax.set_xlim(-1.4, 3 * (n + 0.6)); ax.set_ylim(-1.0, n + 1.1); ax.set_aspect("equal"); ax.axis("off")
        return col

    draw(axs[0], [("loop 3 input (carried state)", BLUE, False)], "Before: loop 3's attention table (5 keys max)")
    draw(axs[1], [("loop 3 input (raw emb)", BLUE, False), ("loop 2 output", RED, True), ("loop 1 output", "#e59866", True)],
         "MoLT-KV: loop 3's attention table (up to 5 + 4 + 4 keys, one softmax)")
    axs[0].text(-1.3, n / 2, "queries\n(rows)", fontsize=10, ha="center", va="center", rotation=90)
    axs[1].text(-1.3, n / 2, "queries\n(rows)", fontsize=10, ha="center", va="center", rotation=90)
    fig.suptitle("MoLT-style loops: what one loop's attention can look at", fontweight="bold", fontsize=14)
    caption(fig, "Coloured cell = this query (row) may attend to this key (column). Orange outline = item t, the\n"
                 "row that predicts the next item. Memory is read only at strictly earlier items (diagonal empty),\n"
                 "like the paper, so cached memory never depends on the item being predicted.\n"
                 "Per earlier item, loop 3 chooses: raw embedding, or loop-1 / loop-2 contextual version (useful when\n"
                 "a rare item's raw embedding is poorly trained).", y=0.015)
    fig.tight_layout(rect=(0, 0.17, 1, 0.95)); fig.savefig(OUT / "molt_attention.png", dpi=170); plt.close(fig)


if __name__ == "__main__":
    fig1(); fig5()
