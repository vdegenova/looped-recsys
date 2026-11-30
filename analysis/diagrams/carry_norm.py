"""Diagram of the carry-norm looped SASRec (model B), Attention-Is-All-You-Need style.
Clean layout: every label sits clear of lines; the blog caption carries the explanation.
    uv run --group analysis python analysis/diagrams/carry_norm.py   # -> docs/img/diagrams/carry_norm.png
"""
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams.update({"font.family": "serif", "font.size": 12})
fig, ax = plt.subplots(figsize=(7.6, 10.4))
ax.set_xlim(0, 10); ax.set_ylim(0.3, 14.0); ax.axis("off"); ax.set_aspect("equal")
X = 5.4  # main column
INK, RED, GREEN, PURPLE, BLUE = "#222", "#c0392b", "#2e8b57", "#7d5fb2", "#2c6fbb"


def box(x, y, w, h, t, fc, fs=11, bold=False, ec=INK):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                fc=fc, ec=ec, lw=1.2, zorder=3))
    ax.text(x, y, t, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal", zorder=4)


def arr(pts, c=INK, lw=1.5):
    """Orthogonal polyline arrow through pts; arrowhead on the last segment."""
    for a, b in zip(pts[:-2], pts[1:-1]):
        ax.plot([a[0], b[0]], [a[1], b[1]], color=c, lw=lw, solid_capstyle="round", zorder=2)
    ax.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle="-|>", mutation_scale=13, color=c, lw=lw,
                                 shrinkA=0, shrinkB=0, zorder=2))


# ---- input
box(X, 1.0, 4.6, 0.85, "item + position embeddings  e\n(user's last ≤50 items)", "#f4f6f6", fs=10.5)

# ---- loop container
L, R, B, T = X - 4.0, X + 3.1, 1.9, 9.1
ax.add_patch(FancyBboxPatch((L, B), R - L, T - B, boxstyle="round,pad=0,rounding_size=0.25",
                            fc="#f6f2fb", ec=PURPLE, lw=1.8, ls="--", zorder=1))
ax.text(L + 0.25, T - 0.32, "× R loops, same weights", fontsize=10.5, color=PURPLE, style="italic", va="center")

# inside: carry-norm and input re-injection
box(X - 1.25, 2.75, 2.1, 0.8, "RMSNorm\n(carry-norm)", "#fdebd0", fs=10.5, bold=False)
box(X, 4.0, 4.4, 0.75, "concat [ state ; e ] → Linear", "#e8f6ef", fs=10.5)
# e goes straight up from the input into concat (right side)
arr([(X + 1.25, 1.43), (X + 1.25, 3.62)], c=GREEN)
ax.text(X + 1.42, 2.75, "e", color=GREEN, fontsize=12, style="italic", va="center")
arr([(X - 1.25, 3.15), (X - 1.25, 3.62)], c=RED)

# shared SASRec block
ax.add_patch(FancyBboxPatch((X - 2.65, 4.75), 5.3, 2.75, boxstyle="round,pad=0,rounding_size=0.15",
                            fc="none", ec=BLUE, lw=1.2, zorder=1))
ax.text(X - 2.5, 7.25, "SASRec block", fontsize=9.5, color=BLUE, va="center")
box(X, 5.4, 5.0, 0.72, "LayerNorm → causal self-attention", "#d6eaf8", fs=10.5)
box(X, 6.55, 5.0, 0.72, "LayerNorm → feed-forward", "#d6eaf8", fs=10.5)
arr([(X, 4.38), (X, 5.04)]); arr([(X, 5.76), (X, 6.19)])
box(X, 8.15, 2.4, 0.7, "loop state  h_r", "#ffffff", bold=True)
arr([(X, 6.91), (X, 7.8)])

# loop-back: left of everything, down to RMSNorm
xb = L + 0.55
arr([(X - 1.2, 8.15), (xb, 8.15), (xb, 2.75), (X - 2.3, 2.75)], c=RED, lw=2)
ax.text(xb - 0.22, 5.45, "carried to the next loop", color=RED, fontsize=10, rotation=90, ha="center", va="center")

# ---- readout
arr([(X, 8.5), (X, 10.07)])
ax.text(X + 0.15, 9.55, "h_1 … h_R", fontsize=10, color="#555", va="center")
box(X, 10.55, 5.6, 0.95, "readout: weighted mix of h_1 … h_R\n(weights chosen from h_R)", "#fef9e7", fs=10.5)
box(X, 11.85, 6.2, 0.7, "LayerNorm → dot product with item embeddings", "#f4f6f6", fs=10)
box(X, 13.05, 6.2, 0.7, "score every item → next item", "#f4f6f6", fs=10.5, bold=True)
arr([(X, 11.03), (X, 11.5)]); arr([(X, 12.2), (X, 12.7)])

out = Path(__file__).resolve().parents[2] / "docs" / "img" / "diagrams" / "carry_norm.png"
out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out, dpi=180, bbox_inches="tight", pad_inches=0.15, facecolor="white")
print(out)
