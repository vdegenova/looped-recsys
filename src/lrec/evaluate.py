"""Per-user evaluation of saved checkpoints (runs/<name>/model.pt), no retraining.

For each run: the rank of every user's test target at several serving loop counts, metrics by user segment
(history length, target popularity). Writes runs/<name>/eval.json and runs/<name>/ranks.npz; the per-user
ranks feed analysis/significance.py.

    uv run python -m lrec.evaluate fix_beauty_cn_s1 fin_beauty_sas2_s1 ...
"""

from __future__ import annotations

import json
import sys
from argparse import Namespace

import numpy as np
import torch

from lrec.data import eval_tensors, load_dataset, train_tensors
from lrec.model import build_model
from lrec.train import RUNS_DIR, exclude_seen, pick_device, target_ranks

HISTORY_EDGES = [0, 5, 10, 20, 50, 10**9]
POPULARITY_EDGES = [0, 10, 50, 200, 1000, 10**9]


def metrics(r) -> dict:
    r = np.asarray(r, dtype=np.float64)
    out = {}
    for k in (5, 10, 20):
        hit = r < k
        out[f"HR@{k}"] = float(hit.mean())
        out[f"NDCG@{k}"] = float((hit / np.log2(r + 2)).mean())
    out["MRR"] = float((1 / (r + 1)).mean())
    return out


def evaluate_run(name: str, device, cache: dict) -> None:
    rd = RUNS_DIR / name
    if not (rd / "model.pt").exists():
        print("no checkpoint:", name)
        return
    a = Namespace(**json.loads((rd / "result.json").read_text())["args"])
    if a.dataset not in cache:
        cache[a.dataset] = load_dataset(a.dataset)
    data = cache[a.dataset]
    wt = a.arch == "hstu" and not a.no_time
    te = eval_tensors(data, a.max_len, "test", with_time=wt)
    x, y = te[:2]
    t = te[2] if wt else None
    model = build_model(a, data.n_items)
    model.load_state_dict(torch.load(rd / "model.pt", map_location="cpu"))
    model.to(device)
    loops = sorted({1, 2, 3, 4, 6, 8} if a.loops > 1 else {a.loops})
    R = {r: torch.cat([rk for rk, _ in target_ranks(model, x, y, device, loops=r, exclude_seen=exclude_seen(a), t=t)])
         .numpy() for r in loops}
    hist = (x > 0).sum(1).numpy()  # context items
    _, ytr = train_tensors(data, a.max_len)
    pop = np.bincount(ytr[ytr > 0].numpy(), minlength=data.n_items + 1)[y.numpy()]  # train-split target frequency
    res = {"run": name, "trained_loops": a.loops, "loops": {str(r): metrics(v) for r, v in R.items()}, "segments": {}}
    for seg_name, vals, edges in (("history_len", hist, HISTORY_EDGES), ("target_pop", pop, POPULARITY_EDGES)):
        seg = {}
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (vals >= lo) & (vals < hi)
            if m.sum() >= 50:
                seg[f"{lo}-{hi if hi < 10**9 else 'inf'}"] = {
                    "n": int(m.sum()), **{str(r): metrics(v[m])["NDCG@10"] for r, v in R.items()}}
        res["segments"][seg_name] = seg
    (rd / "eval.json").write_text(json.dumps(res, indent=2))
    np.savez_compressed(rd / "ranks.npz", **{f"loops_{r}": v.astype(np.int32) for r, v in R.items()}, hist=hist, pop=pop)
    print(name, "NDCG@10 by loops", {r: round(v["NDCG@10"], 4) for r, v in res["loops"].items()})


def main(names: list[str]) -> None:
    device, cache = pick_device(), {}
    for n in names:
        evaluate_run(n, device, cache)


if __name__ == "__main__":
    main(sys.argv[1:])
