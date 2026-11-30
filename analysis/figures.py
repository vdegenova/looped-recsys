"""Results figures from the write-up -> docs/img/results/*.png.

    uv run --group analysis python analysis/figures.py

sota.png        test NDCG@10 under TIGER's setup: published semantic-ID models vs our tuned baselines vs looped
vs_sasrec.png   looped model and tuned HSTU relative to the best separately trained SASRec, per dataset
regimes.png     training fit vs test accuracy: sparse Beauty (over-fitting) vs dense MovieLens (capacity-bound)
segments.png    where the final looped model wins on Beauty: by user history length and by target-item popularity
loops.png       accuracy by serving loop count for each loop mechanism, and how much the state changes per loop
molt.png        MoLT-style loops: flat accuracy from loop 1, while attention to earlier loops rises to ~50%
"""

from __future__ import annotations

import numpy as np

from common import FIGS, HSTU, LOOP, PUBLISHED, SAS, best_on_val, evals, mean_std, runs, style

plt = style()
OUT = FIGS / "results"
OUT.mkdir(parents=True, exist_ok=True)


def save(fig, name):
    fig.savefig(OUT / name, dpi=170, bbox_inches="tight")
    plt.close(fig)
    print(OUT / name)


def sota():
    ds_names = {"beauty": "Beauty", "toys": "Toys", "sports": "Sports"}
    greys = ["#b9b9b9", "#a6a6a6", "#939393", "#808080", "#5f5f5f"]
    fig, axs = plt.subplots(1, 3, figsize=(13, 5.4))
    for ax, (ds, nm) in zip(axs, ds_names.items()):
        bars = [(n, c, PUBLISHED[n][ds][3], None) for n, c in zip(list(PUBLISHED)[1:], greys) if ds in PUBLISHED[n]]
        for lab, c, p in (("HSTU (tuned)", "#8fb3dc", f"tp2_{ds}_hstu4"),
                          ("SASRec (tuned)", SAS, best_on_val(f"tp_{ds}_sas2", f"tp_{ds}_sas4")),
                          ("Looped SASRec", LOOP, f"tp2_{ds}_cn")):
            m, s = mean_std(p)
            bars.append((lab, c, m, s))
        for i, (lab, c, v, e) in enumerate(bars):
            ax.bar(i, v, color=c, width=.75, yerr=e, capsize=3 if e else 0, ecolor="#333")
            ax.text(i, v * 1.01 + (e or 0), f"{v:.4f}", ha="center", va="bottom", fontsize=8.5, rotation=90)
        ax.set_xticks(range(len(bars)))
        ax.set_xticklabels([b[0] for b in bars], rotation=55, ha="right", fontsize=9.5)
        ax.get_xticklabels()[-1].set_fontweight("bold")
        ax.get_xticklabels()[-1].set_color(LOOP)
        ax.set_title(f"Amazon {nm}", fontweight="bold")
        ax.set_ylim(0, max(b[2] for b in bars) * 1.25)
    axs[0].set_ylabel("test NDCG@10 (TIGER's setup)")
    fig.text(0.5, -0.01, "grey = published semantic-ID models (numbers from each paper)   blue = item-ID baselines tuned "
             "and trained here   red = looped model   error bars = std over 3 seeds", ha="center", fontsize=9.5,
             color="#444")
    fig.tight_layout()
    save(fig, "sota.png")


def vs_sasrec():
    m = lambda p: (mean_std(p) or (None,))[0]  # noqa: E731
    data = {  # dataset: (looped, [separate SASRec], HSTU)
        "Beauty\n(sparse)": (m("fix_beauty_cn"), [m(f"fin_beauty_sas{L}") for L in (1, 2, 4, 8)], m("htune_beauty_d256_dr5")),
        "Toys\n(sparse)": (m("sp_toys_cn"), [m("sp_toys_sas2"), m("sp_toys_sas4")], m("sp_toys_hstu4")),
        "Sports\n(sparse)": (m("sp_sports_cn"), [m("sp_sports_sas2"), m("sp_sports_sas4")], m("sp_sports_hstu4")),
        "MovieLens-1M\n(dense)": (m("fix_ml1m_cn"), [m(f"fin_ml1m_sas{L}") for L in (1, 2, 4, 8)], m("fin_ml1m_hstu8")),
    }
    fig, ax = plt.subplots(figsize=(9, 5.2))
    for i, (_, (lp, sas, hs)) in enumerate(data.items()):
        best = max(v for v in sas if v)
        for off, v, c, lab in ((-0.2, lp, LOOP, "looped SASRec (1 shared layer)"),
                               (0.2, hs, SAS, "HSTU, 4 layers (width tuned; MovieLens: repo width, 8 layers)")):
            r = 100 * (v / best - 1)
            ax.bar(i + off, r, 0.36, color=c, label=lab if i == 0 else None)
            ax.text(i + off, r + (0.35 if r >= 0 else -0.35), f"{r:+.1f}%", ha="center",
                    va="bottom" if r >= 0 else "top", fontsize=10.5)
    ax.axhline(0, color="#000", lw=1)
    ax.text(3.55, 0.25, "best separately\ntrained SASRec", fontsize=9, ha="right", va="bottom")
    ax.set_xticks(range(len(data)))
    ax.set_xticklabels(list(data))
    ax.set_ylabel("test NDCG@10 vs best separate SASRec (%)")
    ax.set_ylim(-8, 6)
    ax.legend(loc="lower left", fontsize=10, frameon=False)
    save(fig, "vs_sasrec.png")


def regimes():
    fig, axs = plt.subplots(2, 1, figsize=(6.2, 10), layout="constrained")
    for a, (ds, nm, note) in zip(axs, (
            ("beauty", "Amazon Beauty (sparse)", "deeper fits better but tests no better:\nover-fitting regime, sharing weights helps"),
            ("ml1m", "MovieLens-1M (dense)", "better fit = better test:\ncapacity-bound regime, sharing weights hurts"))):
        for col, sep, (loop, k), lab in ((SAS, ("sas1", "sas2", "sas4", "sas8"), (f"fix_{ds}_cn", 4), "SASRec"),
                                         (HSTU, ("hstu1", "hstu2", "hstu4", "hstu8"), (f"fin_{ds}_lhstu1x8", 8), "HSTU")):
            X = [np.mean([r["history"][-1]["loss"] for r in runs(f"fin_{ds}_{s}")]) for s in sep]
            Y = [mean_std(f"fin_{ds}_{s}")[0] for s in sep]
            a.plot(X, Y, "-D", color=col, ms=7, label=f"{lab} 1/2/4/8 layers (separate)")
            for x, y, s in zip(X, Y, sep):
                a.annotate(s.replace("sas", "").replace("hstu", "") + "L", (x, y),
                           xytext=(6, 5) if col == SAS else (7, -13), textcoords="offset points", fontsize=8.5,
                           color=col, bbox=dict(fc="white", ec="none", pad=0.5, alpha=.85), zorder=5)
            lx = np.mean([r["history"][-1]["loss"] for r in runs(loop)])
            ly = np.mean([r["test_NDCG@10_by_loops"][str(k)] for r in runs(loop)])
            a.plot(lx, ly, "*", color=col, ms=19, mec="k", label=f"looped 1-layer {lab} @{k} loops")
        a.margins(x=0.06, y=0.1)
        a.invert_xaxis()
        a.set_xlabel("final training loss (→ fits training data better)")
        a.set_ylabel("test NDCG@10")
        a.set_title(f"{nm}: fit vs generalization", loc="left", fontweight="bold")
        a.text(0.98, 0.03, note, transform=a.transAxes, fontsize=9, style="italic", ha="right")
        a.legend(fontsize=8)
        a.grid(alpha=.25)
    save(fig, "regimes.png")


def segments():
    fig, axs = plt.subplots(1, 2, figsize=(13, 5), layout="constrained")
    for a, key, title in ((axs[0], "history_len", "user history length (items)"),
                          (axs[1], "target_pop", "popularity of the item to predict (train interactions)")):
        segs = {}
        for e in evals("fix_beauty_cn"):
            for b, v in e["segments"][key].items():
                segs.setdefault(b, [[], v["n"]])[0].append(v["4"])
        base = {L: {} for L in ("sas4", "sas8")}
        for L in base:
            for e in evals(f"fin_beauty_{L}"):
                for b, v in e["segments"][key].items():
                    base[L].setdefault(b, []).append(v["1"])
        bs = list(segs)
        share = np.array([segs[b][1] for b in bs]) / sum(segs[b][1] for b in bs)
        x, w = np.arange(len(bs)), .38
        for off, L, alpha in ((-w / 2, "sas4", .55), (w / 2, "sas8", 1)):
            d = [100 * (np.mean(segs[b][0]) / np.mean(base[L][b]) - 1) for b in bs]
            a.bar(x + off, d, w, color=SAS, alpha=alpha, label=f"looped 1-layer SASRec vs SASRec-{L[3:]}")
        a.axhline(0, color="k", lw=.8)
        a.set_xticks(x)
        a.set_xticklabels([f"{b}\n{s:.0%} of users" for b, s in zip(bs, share)], fontsize=8.5)
        a.set_ylabel("looped relative to separate (%)")
        a.set_xlabel(title)
        a.legend(fontsize=8)
        a.grid(alpha=.25, axis="y")
    fig.suptitle("Amazon Beauty: where the looped model wins and loses", fontweight="bold")
    save(fig, "segments.png")


def loops():
    V = [("fin_{}_lsas1x4nw", "looped, no carry-norm", "#999999", "--"),
         ("fix_{}_cn", "+ carry-norm (final)", LOOP, "-"),
         ("fix_{}_cnaux", "+ carry-norm + loss on every loop", SAS, "-"),
         ("fix_{}_last", "no carry-norm, last-loop readout", "#8e44ad", ":")]
    fig, ax = plt.subplots(2, 2, figsize=(10, 7))
    for j, (ds, title) in enumerate([("beauty", "Amazon Beauty (sparse)"), ("ml1m", "MovieLens-1M (dense)")]):
        a, b = ax[0, j], ax[1, j]
        for pat, lab, c, ls in V:
            rs = runs(pat.format(ds))
            if not rs:
                continue
            ks = [k for k in rs[0]["test_NDCG@10_by_loops"] if int(k) <= 16]
            x = np.array([int(k) for k in ks])
            y = np.array([[r["test_NDCG@10_by_loops"][k] for k in ks] for r in rs])
            a.plot(x, y.mean(0), ls, color=c, lw=2, label=lab, marker="o", ms=3)
            a.fill_between(x, y.min(0), y.max(0), color=c, alpha=.15)
            b.plot(range(1, 9), np.array([r["state_change_by_loop"][:8] for r in rs]).mean(0), ls, color=c, lw=2,
                   marker="o", ms=3, label=lab)
        sx, sy, se = [], [], []
        for L in (1, 2, 4, 8):
            v = [r["test"]["NDCG@10"] for r in runs(f"fin_{ds}_sas{L}")]
            sx.append(L), sy.append(np.mean(v)), se.append((max(v) - min(v)) / 2)
        a.errorbar(sx, sy, yerr=se, fmt="D", color="k", ms=6, capsize=3, label="separate SASRec, L layers")
        a.axhline(max(sy), color="k", lw=.8, ls=(0, (2, 3)))
        a.set_xscale("log", base=2)
        a.set_xticks([1, 2, 4, 8, 16])
        a.set_xticklabels([1, 2, 4, 8, 16])
        a.set_title(title, fontweight="bold")
        a.set_xlabel("layers applied at serving (loops, or L)")
        a.set_ylabel("test NDCG@10")
        b.set_yscale("log")
        b.set_xlabel("loop")
        b.set_ylabel("relative state change (log)")
        b.set_title("does the state settle?", fontsize=10)
    fig.suptitle("Accuracy by loops at serving time: every gain arrives by loop 2", fontweight="bold")
    h, lab = ax[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=3, fontsize=8.5, frameon=False)
    fig.tight_layout(rect=(0, .07, 1, 1))
    save(fig, "loops.png")


def molt():
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 5.2))
    for p, lab, c, ls in (("molt_beauty_af", "MoLT-style looped SASRec", LOOP, "-"),
                          ("fix_beauty_cn", "carry-norm looped SASRec", "#777", "--")):
        r = runs(p)
        ks = [k for k in r[0]["test_NDCG@10_by_loops"] if int(k) <= 16]
        x = np.array([int(k) for k in ks])
        y = np.array([[q["test_NDCG@10_by_loops"][k] for k in ks] for q in r])
        a.plot(x, y.mean(0), ls, color=c, lw=2.2, marker="o", ms=4, label=lab)
        a.fill_between(x, y.min(0), y.max(0), color=c, alpha=.15)
    sx, sy, se = [], [], []
    for L in (1, 2, 4, 8):
        v = [q["test"]["NDCG@10"] for q in runs(f"fin_beauty_sas{L}")]
        sx.append(L), sy.append(np.mean(v)), se.append((max(v) - min(v)) / 2)
    a.errorbar(sx, sy, yerr=se, fmt="D", color="k", ms=6, capsize=3, label="separate SASRec, L layers")
    a.set_xscale("log", base=2)
    a.set_xticks([1, 2, 4, 8, 16])
    a.set_xticklabels([1, 2, 4, 8, 16])
    a.set_xlabel("layer applications at serving (loops, or L)")
    a.set_ylabel("test NDCG@10 (3 seeds)")
    a.set_title("Accuracy: MoLT-style loops are flat from loop 1", fontweight="bold")
    a.legend(fontsize=9, loc="lower right")
    m = np.array([q["mem_attention_by_loop"]["8"] for q in runs("molt_beauty_af")]) * 100
    x = np.arange(2, 9)
    b.bar(x, m.mean(0), color=LOOP, alpha=.8, yerr=[m.mean(0) - m.min(0), m.max(0) - m.mean(0)], capsize=3)
    for xi, v in zip(x, m.mean(0)):
        b.text(xi, v + 1, f"{v:.0f}%", ha="center", fontsize=9)
    b.set_ylim(0, 60)
    b.set_xlabel("loop")
    b.set_ylabel("% of attention on earlier loops' outputs")
    b.set_title("...but they do attend to earlier loops", fontweight="bold")
    fig.suptitle("MoLT-style loops on Amazon Beauty: the memory is used, extra loops still don't help",
                 fontweight="bold")
    fig.tight_layout()
    save(fig, "molt.png")


if __name__ == "__main__":
    for f in (sota, vs_sasrec, regimes, segments, loops, molt):
        f()
