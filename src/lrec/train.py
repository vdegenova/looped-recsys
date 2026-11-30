"""Train one model and write runs/<name>/result.json.

Examples:
    uv run python -m lrec.train --dataset beauty --max-len 50 --d 256 --heads 2 --dropout 0.5 --n-layers 2
    uv run python -m lrec.train --dataset beauty --max-len 50 --d 256 --heads 2 --dropout 0.5 \\
        --n-layers 1 --loops 4 --train-loops poisson:4 --loop-cap 8 --inject concat --readout attn-final --carry-norm rms

Every configuration in the write-up is listed in experiments/jobs/*.txt.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import torch

from lrec.data import eval_tensors, load_dataset, train_tensors
from lrec.model import SASRec, build_model

RUNS_DIR = Path(os.environ.get("LREC_RUNS", Path(__file__).resolve().parents[2] / "runs"))


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def exclude_seen(a) -> bool:
    """MovieLens never repeats a movie per user, so seen items can't be targets; e-commerce can repeat."""
    return (a.dataset == "ml1m") if a.exclude_seen == "auto" else (a.exclude_seen == "yes")


@torch.no_grad()
def target_ranks(model: SASRec, x, y, device, loops=None, bs=512, exclude_seen=False, t=None):
    """Rank of each user's target among all items (0 = top). Yields (ranks, logits) per batch."""
    model.eval()
    for i in range(0, len(x), bs):
        xb, yb = x[i : i + bs].to(device), y[i : i + bs].to(device)
        tb = t[i : i + bs].to(device) if t is not None else None
        lg = model.logits(model.encode(xb, loops=loops, ts=tb)[:, -1])
        tgt = lg.gather(1, (yb - 1).unsqueeze(1))
        if exclude_seen:
            seen = torch.zeros_like(lg, dtype=torch.bool)
            seen.scatter_(1, (xb.clamp(min=1) - 1), xb > 0)
            seen.scatter_(1, (yb - 1).unsqueeze(1), False)  # never mask the target itself
            lg = lg.masked_fill(seen, float("-inf"))
        rank = (lg > tgt).sum(1)
        rank = torch.where(torch.isfinite(tgt.squeeze(1)), rank, torch.full_like(rank, lg.size(1)))  # NaN = miss
        yield rank.cpu(), lg


def evaluate(model: SASRec, x, y, device, loops=None, exclude_seen=False, t=None) -> dict:
    """Full-catalog ranking metrics (no sampled negatives). COV@10 = share of the catalog in anyone's top 10."""
    ranks, top = [], set()
    for rank, lg in target_ranks(model, x, y, device, loops=loops, exclude_seen=exclude_seen, t=t):
        ranks.append(rank)
        top.update(lg.topk(10, dim=1).indices.flatten().tolist())
    r = torch.cat(ranks).float()
    out = {}
    for k in (5, 10, 20, 50, 200):
        hit = (r < k).float()
        out[f"HR@{k}"] = hit.mean().item()
        out[f"NDCG@{k}"] = (hit / torch.log2(r + 2)).mean().item()
    out["MRR"] = (1.0 / (r + 1)).mean().item()
    out["COV@10"] = len(top) / model.n_items
    return out


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_argument_group("data and protocol")
    g.add_argument("--dataset", choices=["ml1m", "beauty", "sports", "toys"], default="ml1m")
    g.add_argument("--max-len", type=int, default=200, help="history length the model sees")
    g.add_argument("--protocol", choices=["strict", "hstu"], default="strict",
                   help="strict: val and test held out, checkpoint chosen on val (used for every result). "
                        "hstu: only the last item held out, chosen on test (only to match the HSTU repo's numbers)")
    g.add_argument("--train-windows", action="store_true",
                   help="train on every max_len window of each history (TIGER's setup: short context, all targets)")
    g.add_argument("--exclude-seen", choices=["auto", "yes", "no"], default="auto",
                   help="mask already-seen items at eval. auto: yes for ml1m, no for Amazon (repeats are real)")
    g = p.add_argument_group("architecture")
    g.add_argument("--arch", choices=["sasrec", "hstu"], default="sasrec")
    g.add_argument("--no-time", action="store_true", help="hstu: drop the relative time bias (position bias only)")
    g.add_argument("--n-layers", type=int, default=2, help="distinct blocks")
    g.add_argument("--loops", type=int, default=1, help="times the block stack is applied (and the reported depth)")
    g.add_argument("--d", type=int, default=50)
    g.add_argument("--heads", type=int, default=1)
    g.add_argument("--dropout", type=float, default=0.2)
    g.add_argument("--temperature", type=float, default=0.05, help="cosine-logit temperature; <=0 = raw dot product")
    g = p.add_argument_group("looping")
    g.add_argument("--train-loops", type=str, default="fixed",
                   help="fixed | poisson:MEAN. poisson samples the loop count per batch from Poisson(exp(N(log MEAN "
                        "- s^2/2, s))), s = 0.5, as in Geiping et al. 2025")
    g.add_argument("--loop-cap", type=int, default=0, help="max sampled training loops (0 = 4 x mean)")
    g.add_argument("--loop-warmup", type=int, default=0,
                   help="ramp the mean loop count linearly from 1 to MEAN over this many epochs (0 = off)")
    g.add_argument("--inject", choices=["none", "concat", "moltkv"], default="none",
                   help="concat: re-inject the input embeddings every loop; moltkv: MoLT-style memory (model.py)")
    g.add_argument("--carry-norm", choices=["none", "rms"], default="none",
                   help="RMS-normalize the carried state before re-injection")
    g.add_argument("--readout", choices=["last", "attn-final"], default="last",
                   help="last loop's state, or a mix of every loop's state weighted by the final state")
    g.add_argument("--loop-aux", type=float, default=0.0, help="weight of an extra next-item loss on every loop")
    g.add_argument("--molt-self", action="store_true", help="moltkv: an item can also read its own earlier loops")
    g.add_argument("--molt-mem", choices=["final", "layer"], default="final",
                   help="moltkv with >1 layer: read earlier loops' final outputs, or the same layer's outputs")
    g = p.add_argument_group("optimization")
    g.add_argument("--epochs", type=int, default=200)
    g.add_argument("--bs", type=int, default=128)
    g.add_argument("--lr", type=float, default=1e-3)
    g.add_argument("--wd", type=float, default=0.0)
    g.add_argument("--patience", type=int, default=20, help="evaluations without a val NDCG@10 gain before stopping")
    g.add_argument("--eval-every", type=int, default=5, help="epochs between validation evaluations")
    g.add_argument("--seed", type=int, default=42)
    g = p.add_argument_group("output")
    g.add_argument("--name", type=str, default=None, help="run directory name under runs/")
    g.add_argument("--save-ckpt", action="store_true", help="save the best (val) weights to runs/<name>/model.pt")
    return p.parse_args(argv)


def main(argv=None) -> None:
    a = parse_args(argv)
    torch.manual_seed(a.seed)
    device = pick_device()
    data = load_dataset(a.dataset)
    hstu = a.protocol == "hstu"
    wt = a.arch == "hstu" and not a.no_time  # timestamps only feed HSTU's relative time bias
    tr = train_tensors(data, a.max_len, holdout=1 if hstu else 2, windows=a.train_windows, with_time=wt)
    te = eval_tensors(data, a.max_len, "test", with_time=wt)
    va = te if hstu else eval_tensors(data, a.max_len, "val", with_time=wt)
    (xtr, ytr), (xte, yte), (xva, yva) = tr[:2], te[:2], va[:2]
    ttr, tte, tva = (tr[2], te[2], va[2]) if wt else (None, None, None)
    ex = exclude_seen(a)
    n_int = sum(len(s) for s in data.seqs)
    print(f"users={data.n_users} items={data.n_items} interactions={n_int} train_rows={len(xtr)} "
          f"train_targets={int((ytr > 0).sum())} device={device}")

    model = build_model(a, data.n_items).to(device)
    loop_rng = random.Random(a.seed)  # separate RNG, so fixed-depth runs don't depend on it
    cur_ep = [1]

    def sample_loops() -> int | None:
        if a.train_loops == "fixed":
            return None
        kind, *vals = a.train_loops.split(":")
        if kind != "poisson":
            raise ValueError(a.train_loops)
        mean, sd = float(vals[0]), 0.5
        cap = a.loop_cap or int(4 * mean)
        if a.loop_warmup and cur_ep[0] <= a.loop_warmup:
            mean = 1 + (mean - 1) * (cur_ep[0] - 1) / a.loop_warmup
        lam = math.exp(loop_rng.gauss(math.log(mean) - sd**2 / 2, sd))
        L, k, prod = math.exp(-lam), 0, 1.0  # Knuth's Poisson sampler, then clamp to [1, cap]
        while True:
            prod *= loop_rng.random()
            if prod <= L:
                break
            k += 1
        return max(1, min(k, cap))

    n_params = sum(p.numel() for p in model.parameters())
    print(f"params={n_params:,} blocks={a.n_layers} loops={a.loops}")
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.98), weight_decay=a.wd)

    name = a.name or f"{a.dataset}_{a.arch}_L{a.n_layers}x{a.loops}_s{a.seed}"
    run_dir = RUNS_DIR / name
    run_dir.mkdir(parents=True, exist_ok=True)
    best, best_state, bad, history = -1.0, None, 0, []
    t0 = time.time()
    for ep in range(1, a.epochs + 1):
        cur_ep[0] = ep
        model.train()
        perm = torch.randperm(len(xtr))
        tot = 0.0
        for i in range(0, len(perm), a.bs):
            idx = perm[i : i + a.bs]
            loss = model.loss(xtr[idx].to(device), ytr[idx].to(device), loops=sample_loops(),
                              ts=ttr[idx].to(device) if wt else None)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += loss.item() * len(idx)
        if ep % a.eval_every == 0 or ep == a.epochs:
            m = evaluate(model, xva, yva, device, exclude_seen=ex, t=tva)
            history.append({"epoch": ep, "loss": tot / len(perm), **m})
            print(f"ep {ep:3d} loss {tot/len(perm):.4f} val HR@10 {m['HR@10']:.4f} "
                  f"NDCG@10 {m['NDCG@10']:.4f} ({time.time()-t0:.0f}s)", flush=True)
            if m["NDCG@10"] > best:
                best, bad = m["NDCG@10"], 0
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= a.patience:
                    print("early stop")
                    break

    model.load_state_dict(best_state)
    if a.save_ckpt:
        torch.save({k: v.cpu() for k, v in best_state.items()}, run_dir / "model.pt")
    test = evaluate(model, xte, yte, device, exclude_seen=ex, t=tte)
    # serving-depth sweep: same weights, different loop counts at inference
    looped = a.loops > 1 or a.train_loops != "fixed"
    rs = {1, 2, 4, 8, a.loops} | ({3, 6, 12, 16, 32} if a.n_layers == 1 else {3, 6, 12, 16} if looped else set())
    sweep = {r: evaluate(model, xte, yte, device, loops=r, exclude_seen=ex, t=tte)["NDCG@10"] for r in sorted(rs)}
    # does the state converge as we loop? relative change per loop at the last position
    deltas: list[float] = []
    model.eval()
    with torch.no_grad():
        model.encode(xte[:512].to(device), loops=32 // a.n_layers, deltas=deltas,
                     ts=tte[:512].to(device) if wt else None)
    ro_w = {}
    if a.readout == "attn-final" and looped:  # readout weight per loop, at several serving depths
        with torch.no_grad():
            for r in (a.loops, 8, 16):
                model.encode(xte[:512].to(device), loops=r, ts=tte[:512].to(device) if wt else None)
                ro_w[r] = [round(v, 4) for v in model._ro_weights.cpu().tolist()]
    mem_frac = {}
    if a.inject == "moltkv":  # attention mass each loop puts on earlier-loop memory (loop 1 has none)
        model._probe = True
        with torch.no_grad():
            for r in (4, 8):
                model.encode(xte[:512].to(device), loops=r)
                mem_frac[r] = [round(v, 4) for v in model._mem_fracs]
        model._probe = False
        print("memory attention mass by loop", mem_frac)
    result = {
        "args": vars(a), "params": n_params, "best_val_NDCG@10": best, "test": test,
        "test_NDCG@10_by_loops": sweep, "readout_weights": ro_w, "state_change_by_loop": deltas,
        "mem_attention_by_loop": mem_frac, "minutes": (time.time() - t0) / 60, "history": history,
    }
    (run_dir / "result.json").write_text(json.dumps(result, indent=2))
    print("TEST", {k: round(v, 4) for k, v in test.items()})
    print("NDCG@10 by inference loops", {k: round(v, 4) for k, v in sweep.items()})


if __name__ == "__main__":
    main()
