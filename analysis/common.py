"""Shared helpers for the analysis scripts: where runs live, seed means, published numbers, plot style.

By default every script reads the results shipped in results/runs (so figures and tables rebuild without training).
Point LREC_RESULTS at your own runs/ directory to rebuild them from a fresh replication:

    LREC_RESULTS=runs uv run --group analysis python analysis/tables.py
"""

from __future__ import annotations

import json
import os
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = Path(os.environ.get("LREC_RESULTS", ROOT / "results" / "runs"))
if not RUNS.is_absolute():
    RUNS = ROOT / RUNS
FIGS = ROOT / "docs" / "img"
SEEDS = (1, 2, 3)

# Colors used across figures: looped model red, item-ID baselines blue/green, published models grey.
LOOP, SAS, HSTU, GREY = "#c0392b", "#2c6fbb", "#1b7f3b", "#8a8a8a"

# Published semantic-ID results under TIGER's protocol (history <= 20, Amazon 2014 5-core), from each paper.
# (Recall@5, NDCG@5, Recall@10, NDCG@10). Sources: TIGER (arXiv 2305.05065), ActionPiece (2502.13581, Table 4,
# mean of 5 seeds, no Toys), COBRA (2503.02453, Table 2), RPG (2506.05781, Table 2), BRIDGE (2611.07425, Table 2;
# history 32). "SASRec (as reported)" is the 2020 S3-Rec number those papers carry forward.
PUBLISHED = {
    "SASRec (as reported)": {"beauty": (.0387, .0249, .0605, .0318), "sports": (.0233, .0154, .0350, .0192),
                             "toys": (.0463, .0306, .0675, .0374)},
    "TIGER": {"beauty": (.0454, .0321, .0648, .0384), "sports": (.0264, .0181, .0400, .0225),
              "toys": (.0521, .0371, .0712, .0432)},
    "ActionPiece": {"beauty": (.0511, .0340, .0775, .0424), "sports": (.0316, .0205, .0500, .0264)},
    "COBRA": {"beauty": (.0537, .0395, .0725, .0456), "sports": (.0305, .0215, .0434, .0257),
              "toys": (.0619, .0462, .0781, .0515)},
    "RPG": {"beauty": (.0550, .0381, .0809, .0464), "sports": (.0314, .0216, .0463, .0263),
            "toys": (.0592, .0401, .0869, .0490)},
    "BRIDGE": {"beauty": (.0607, .0443, .0835, .0520), "sports": (.0340, .0239, .0478, .0284),
               "toys": (.0684, .0501, .0886, .0572)},
}


def runs(prefix: str) -> list[dict] | None:
    """result.json of <prefix>_s1..s3, or None unless all three seeds exist."""
    fs = [RUNS / f"{prefix}_s{s}" / "result.json" for s in SEEDS]
    return [json.loads(f.read_text()) for f in fs] if all(f.exists() for f in fs) else None


def evals(prefix: str) -> list[dict] | None:
    """eval.json (per-user evaluation, see lrec.evaluate) of <prefix>_s1..s3, or None."""
    fs = [RUNS / f"{prefix}_s{s}" / "eval.json" for s in SEEDS]
    return [json.loads(f.read_text()) for f in fs] if all(f.exists() for f in fs) else None


def mean_std(prefix: str, key: str = "NDCG@10", by_loops: str | None = None) -> tuple[float, float] | None:
    """Seed mean and sample std of a test metric (or of NDCG@10 at a given serving loop count)."""
    r = runs(prefix)
    if not r:
        return None
    v = [x["test_NDCG@10_by_loops"][by_loops] if by_loops else x["test"][key] for x in r]
    if by_loops and any(by_loops not in x["test_NDCG@10_by_loops"] for x in r):
        return None
    return st.mean(v), st.stdev(v)


def best_on_val(*prefixes: str) -> str:
    """The prefix with the best mean validation NDCG@10 (how we pick a baseline's depth without peeking at test)."""
    return max(prefixes, key=lambda p: st.mean(x["best_val_NDCG@10"] for x in runs(p)))


def style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    FIGS.mkdir(parents=True, exist_ok=True)
    return plt
