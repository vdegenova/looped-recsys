"""Results tables (Markdown) -> results/tables.md. The same three tables as the write-up.

Test metrics, mean ± sample std over 3 seeds. **Bold** = best in column, _italic_ = second best.
Significance marks on the looped model's competitors (Table 2, NDCG@10): † looped significantly better in all
3 seeds, ‡ in 2, ° in 1 (per-user paired bootstrap, analysis/significance.py).

    uv run python analysis/tables.py
"""

from __future__ import annotations

import json

from common import PUBLISHED, ROOT, best_on_val, mean_std

SIGMARK = {3: "†", 2: "‡", 1: "°", 0: ""}


def rank_marks(col: list[float | None]) -> dict[int, str]:
    vals = sorted({round(v, 6) for v in col if v is not None}, reverse=True)
    m = {}
    for i, v in enumerate(col):
        if v is None:
            continue
        if round(v, 6) == vals[0]:
            m[i] = "best"
        elif len(vals) > 1 and round(v, 6) == vals[1]:
            m[i] = "second"
    return m


def cell(x, mark=None, sig="", std=True) -> str:
    if x is None:
        return "–"
    mean, sd = x if isinstance(x, tuple) else (x, None)
    s = f"{mean:.4f}"
    s = f"**{s}**" if mark == "best" else f"_{s}_" if mark == "second" else s
    if std and sd is not None:
        s += f" ±{sd:.4f}"
    return s + sig


def table(header: list[str], rows: list[tuple[str, list]], sigs=None, std_rows=None, rule_before=None) -> str:
    """rows: (label, [value | (mean, std) | None]). Marks best/second per column across all rows."""
    cols = list(zip(*[[v[0] if isinstance(v, tuple) else v for v in r] for _, r in rows]))
    marks = [rank_marks(list(c)) for c in cols]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for i, (lab, vals) in enumerate(rows):
        if rule_before is not None and i == rule_before:
            lines.append("| " + " | ".join(["*ours*" if j == 0 else "" for j in range(len(header))]) + " |")
        std = std_rows is None or std_rows[i]
        cells = [cell(v, marks[j].get(i), (sigs or {}).get((i, j), ""), std) for j, v in enumerate(vals)]
        lines.append(f"| {lab} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def tiger_protocol() -> str:
    ds = [("Beauty", "beauty"), ("Sports", "sports"), ("Toys", "toys")]
    keys = ("HR@5", "NDCG@5", "HR@10", "NDCG@10")
    ours = {"SASRec, tuned": {d: best_on_val(f"tp_{d}_sas2", f"tp_{d}_sas4") for _, d in ds},
            "HSTU, 4 layers, width 256": {d: f"tp2_{d}_hstu4" for _, d in ds},
            "**Looped SASRec, 1 shared layer**": {d: f"tp2_{d}_cn" for _, d in ds}}
    rows = [(n, [PUBLISHED[n].get(d, (None,) * 4)[m] for _, d in ds for m in range(4)]) for n in PUBLISHED]
    rows += [(n, [mean_std(p[d], k) for _, d in ds for k in keys]) for n, p in ours.items()]
    header = ["Model"] + [f"{n} {m}" for n, _ in ds for m in ("R@5", "N@5", "R@10", "N@10")]
    return table(header, rows, std_rows=[False] * len(PUBLISHED) + [True] * len(ours), rule_before=len(PUBLISHED))


def main_results() -> str:
    sig = json.loads((ROOT / "results" / "significance.json").read_text())
    ds = [("Beauty", "beauty"), ("Toys", "toys"), ("Sports", "sports"), ("MovieLens-1M", "ml1m")]
    rows = [
        ("SASRec, 1 layer", {"beauty": "fin_beauty_sas1", "ml1m": "fin_ml1m_sas1"}),
        ("SASRec, 2 layers", {"beauty": "fin_beauty_sas2", "toys": "sp_toys_sas2", "sports": "sp_sports_sas2",
                              "ml1m": "fin_ml1m_sas2"}),
        ("SASRec, 4 layers", {"beauty": "fin_beauty_sas4", "toys": "sp_toys_sas4", "sports": "sp_sports_sas4",
                              "ml1m": "fin_ml1m_sas4"}),
        ("SASRec, 8 layers", {"beauty": "fin_beauty_sas8", "ml1m": "fin_ml1m_sas8"}),
        ("HSTU, 4 layers (width 256)", {"beauty": "htune_beauty_d256_dr5", "toys": "sp_toys_hstu4",
                                        "sports": "sp_sports_hstu4"}),
        ("HSTU, 8 layers (repo width 50)", {"beauty": "fin_beauty_hstu8", "ml1m": "fin_ml1m_hstu8"}),
        ("**Looped SASRec, 1 shared layer**", {"beauty": "fix_beauty_cn", "toys": "sp_toys_cn",
                                               "sports": "sp_sports_cn", "ml1m": "fix_ml1m_cn"}),
    ]
    vals, sigs = [], {}
    for i, (_, p) in enumerate(rows):
        v = []
        for j, (_, d) in enumerate(ds):
            for k, key in enumerate(("NDCG@10", "HR@10")):
                v.append(mean_std(p[d], key) if d in p else None)
                if key == "NDCG@10" and d in p:
                    base = p[d].replace("htune_beauty_d256_dr5", "")  # not part of the bootstrap comparisons
                    n = sig.get(d, {}).get(base, {}).get("significant_seeds", 0)
                    if n:
                        sigs[(i, 2 * j + k)] = SIGMARK[n]
        vals.append(v)
    header = ["Model"] + [f"{n} {m}" for n, _ in ds for m in ("NDCG@10", "R@10")]
    return table(header, [(lab, v) for (lab, _), v in zip(rows, vals)], sigs=sigs)


def loop_mechanisms() -> str:
    L = ("1", "2", "4", "8", "16")
    rows = [("Looped, no carry-norm", "fin_beauty_lsas1x4nw"),
            ("Looped, no carry-norm, last-loop readout (instead of mix)", "fix_beauty_last"),
            ("**Looped + carry-norm (final)**", "fix_beauty_cn"),
            ("Looped + carry-norm + loss on every loop", "fix_beauty_cnaux"),
            ("MoLT-style memory, no carried state", "molt_beauty_af")]
    data = [(lab, [mean_std(p, by_loops=k) for k in L]) for lab, p in rows]
    data.append(("Separate SASRec, L = loops layers",
                 [mean_std(f"fin_beauty_sas{k}") if k in ("1", "2", "4", "8") else None for k in L]))
    return table(["Loop mechanism"] + [f"{k} loop{'s' if k != '1' else ''}" for k in L], data)


def main() -> None:
    if not (ROOT / "results" / "significance.json").exists():
        import significance
        significance.main()
    md = f"""# Results tables

Generated by `analysis/tables.py` from `{"results/runs"}`. Test set, mean ± sample std over 3 seeds.
**Bold** = best in column, _italic_ = second best. R = Recall (HR), N = NDCG.

## Table 1. Against published semantic-ID models (TIGER's evaluation setup)

History ≤ 20, trained on every window (`experiments/jobs/tiger_protocol.txt`). Top block: numbers as published
(no std reported). Bottom block: our runs. Different codebases, so read the top block as a reference point,
not a head-to-head. "SASRec, tuned" is the 2- or 4-layer model, whichever is better on validation.

{tiger_protocol()}

## Table 2. Against SASRec and HSTU at every depth, sparse and dense data

Our main setup (`experiments/jobs/main.txt`): history ≤ 50 on Amazon, 200 on MovieLens; last item held out for
test, second-to-last for validation; ranked against the full catalog; checkpoint chosen on validation NDCG@10.
Marks on a baseline's NDCG@10: the looped model is significantly better (per-user paired bootstrap, 95%)
in all 3 seeds †, 2 seeds ‡, 1 seed °. – = not run.

{main_results()}

## Table 3. Loop mechanisms on Amazon Beauty: test NDCG@10 by loops at serving time

Same weights served at different loop counts. The bottom row is a separately trained SASRec with that many layers.

{loop_mechanisms()}
"""
    (ROOT / "results" / "tables.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
