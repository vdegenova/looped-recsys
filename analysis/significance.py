"""Per-user paired bootstrap: is the looped model's NDCG@10 significantly higher than each baseline's?

For each dataset, baseline and seed s, compares looped seed s with baseline seed s on the same test users:
per-user NDCG@10 difference, 2000 bootstrap resamples of users, significant if the 95% CI excludes zero.
Needs runs/<name>/ranks.npz (written by lrec.evaluate; shipped in results/runs for these runs).

    uv run python analysis/significance.py        # prints the table and writes results/significance.json
"""

from __future__ import annotations

import json

import numpy as np

from common import ROOT, RUNS, SEEDS

COMPARISONS = {  # dataset: (looped model, [baselines])
    "beauty": ("fix_beauty_cn", ["fin_beauty_sas2", "fin_beauty_sas4", "fin_beauty_sas8"]),
    "toys": ("sp_toys_cn", ["sp_toys_sas2", "sp_toys_sas4", "sp_toys_hstu4"]),
    "sports": ("sp_sports_cn", ["sp_sports_sas2", "sp_sports_sas4", "sp_sports_hstu4"]),
}


def user_ndcg10(run: str) -> np.ndarray:
    """Per-user NDCG@10 at the run's trained loop count."""
    z = np.load(RUNS / run / "ranks.npz")
    trained = json.loads((RUNS / run / "result.json").read_text())["args"]["loops"]
    r = z[f"loops_{trained}"]
    return (r < 10) / np.log2(r + 2)


def paired_bootstrap(a: np.ndarray, b: np.ndarray, n: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    d = a - b
    rng = np.random.default_rng(seed)
    boot = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)])
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return float(d.mean()), float(lo), float(hi)


def main() -> dict:
    out, total, sig = {}, 0, 0
    for ds, (loop, bases) in COMPARISONS.items():
        for base in bases:
            rows = []
            for s in SEEDS:
                diff, lo, hi = paired_bootstrap(user_ndcg10(f"{loop}_s{s}"), user_ndcg10(f"{base}_s{s}"))
                rows.append({"seed": s, "mean_diff": diff, "ci95": [lo, hi], "significant": lo > 0})
            k = sum(r["significant"] for r in rows)
            total, sig = total + len(rows), sig + k
            out.setdefault(ds, {})[base] = {"significant_seeds": k, "per_seed": rows}
            print(f"{ds:7s} looped vs {base:18s} significant in {k}/3 seeds   "
                  + "  ".join(f"{r['mean_diff']:+.4f} [{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}]" for r in rows))
    print(f"\nlooped model significantly better in {sig} of {total} seed-paired comparisons")
    (ROOT / "results" / "significance.json").write_text(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    main()
